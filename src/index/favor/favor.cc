#include "index/favor/favor_config.h"

// FAVOR bundles an upstream HNSW ABI that differs from Knowhere's fork.
// Rename only this translation unit's bundled symbols to prevent ODR collisions.
#define hnswlib favor_hnswlib
#include <favor.h>
#undef hnswlib

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "knowhere/comp/task.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/operands.h"
#include "knowhere/prometheus_client.h"

namespace knowhere {
namespace {

// Register lazily to avoid cross-translation-unit initialization order dependencies.
struct FavorCounters {
    prometheus::Counter& executed = prometheus::BuildCounter()
        .Name("milvus_favor_executed_queries_total").Help("Queries executed by FAVOR")
        .Register(knowhere::prometheusClient->GetRegistry()).Add({});
    prometheus::Counter& pushdown = prometheus::BuildCounter()
        .Name("milvus_favor_pushdown_queries_total").Help("FAVOR queries with scalar pushdown")
        .Register(knowhere::prometheusClient->GetRegistry()).Add({});
    prometheus::Counter& bitset = prometheus::BuildCounter()
        .Name("milvus_favor_bitset_queries_total").Help("FAVOR fallback queries with exclusion bitsets")
        .Register(knowhere::prometheusClient->GetRegistry()).Add({});
    prometheus::Counter& graph = prometheus::BuildCounter()
        .Name("milvus_favor_graph_queries_total").Help("FAVOR queries routed to graph search")
        .Register(knowhere::prometheusClient->GetRegistry()).Add({});
    prometheus::Counter& scan = prometheus::BuildCounter()
        .Name("milvus_favor_scan_queries_total").Help("FAVOR queries routed to predicate scan")
        .Register(knowhere::prometheusClient->GetRegistry()).Add({});
};

FavorCounters&
Counters() {
    static FavorCounters counters;
    return counters;
}

const char*
FavorOperator(FavorOp op) {
    switch (op) {
        case FavorOp::EQ: return "==";
        case FavorOp::NE: return "!=";
        case FavorOp::GT: return ">";
        case FavorOp::LT: return "<";
        case FavorOp::GE: return ">=";
        case FavorOp::LE: return "<=";
        case FavorOp::IN: return "IN";
    }
    throw std::invalid_argument("Invalid FAVOR operator");
}
}  // namespace

template <typename DataType>
class FavorIndexNode : public IndexNode {
    static_assert(std::is_same_v<DataType, fp32>);

 public:
    FavorIndexNode(const int32_t& version, const Object& /*object*/) : IndexNode(version) {
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool /*use_knowhere_build_pool*/) override {
        return GuardedCall([&]() -> Status {
            if (!dataset || dataset->GetDim() <= 0 || dataset->GetDim() > std::numeric_limits<int>::max() ||
                dataset->GetRows() < 0 ||
                dataset->GetRows() > std::numeric_limits<int>::max()) return Status::invalid_args;
            const auto& config = static_cast<const FavorConfig&>(*cfg);
            auto space = std::make_unique<favor_hnswlib::L2Space>(dataset->GetDim());
            auto index = std::make_unique<favor::FAVOR<float>>(space.get(), dataset->GetRows(),
                                                            config.M.value(), config.efConstruction.value(), 1);
            std::unique_lock lock(state_mutex_);
            favor_index_ = std::move(index);
            space_ = std::move(space);
            dim_ = dataset->GetDim();
            ResetBinding();
            return Status::success;
        });
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        return GuardedCall([&]() -> Status {
            std::unique_lock lock(state_mutex_);
            if (!favor_index_) {
                return Status::index_not_trained;
            }
            if (!dataset || dataset->GetDim() != dim_ || dataset->GetRows() < 0 ||
                static_cast<size_t>(dataset->GetRows()) != favor_index_->max_elements_ ||
                (dataset->GetRows() != 0 && !dataset->GetTensor())) return Status::invalid_args;
            if (favor_index_->cur_element_count != 0) {
                return Status::invalid_args;
            }
            const auto& config = static_cast<const FavorConfig&>(*cfg);
            // Sealed indexes are immutable. Keep a failed build out of the published node.
            auto index = std::move(favor_index_);
            auto insert = [&] {
                std::unique_ptr<ThreadPool::ScopedBuildOmpSetter> setter;
                if (config.num_build_thread.has_value()) {
                    setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>(config.num_build_thread.value());
                } else {
                    setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>();
                }
                const auto* vectors = static_cast<const float*>(dataset->GetTensor());
                std::exception_ptr failure;
                std::mutex failure_mutex;
#pragma omp parallel for schedule(dynamic)
                for (int64_t row = 0; row < dataset->GetRows(); ++row) {
                    try {
                        float attribute = 0.0f;
                        index->addPoint(vectors + row * dim_, static_cast<favor_hnswlib::labeltype>(row), &attribute);
                    } catch (...) {
                        std::lock_guard failure_lock(failure_mutex);
                        if (!failure) {
                            failure = std::current_exception();
                        }
                    }
                }
                if (failure) {
                    std::rethrow_exception(failure);
                }
            };
            if (use_knowhere_build_pool) {
                ThreadPool::GetGlobalBuildThreadPool()->push(insert).get();
            } else {
                insert();
            }
            favor_index_ = std::move(index);
            ResetBinding();
            return Status::success;
        });
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* /*op_context*/) const override {
        return GuardedCall([&]() -> expected<DataSetPtr> {
            if (!dataset) {
                return expected<DataSetPtr>::Err(Status::invalid_args, "Null FAVOR query dataset");
            }
            const auto& config = static_cast<const FavorConfig&>(*cfg);
            const int64_t nq = dataset->GetRows();
            const size_t k = config.k.value();
            const size_t ef = config.ef.value_or(std::max(config.k.value(), 16));
            auto predicates = dataset->GetFavorPredicates();
            auto table = dataset->GetFavorAttrTable();
            const bool pushdown = predicates && !predicates->conditions.empty() && table;
            // Readers hold this lock through the entire batch; rebinding excludes all readers.
            std::shared_lock lock(state_mutex_);
            if (!favor_index_) {
                return expected<DataSetPtr>::Err(Status::empty_index, "FAVOR index is not loaded");
            }
            if (nq < 0 || dataset->GetDim() != dim_ || (nq != 0 && !dataset->GetTensor()) ||
                k == 0 || ef < k || static_cast<uint64_t>(nq) > std::numeric_limits<size_t>::max() / k)
                return expected<DataSetPtr>::Err(Status::invalid_args, "Invalid FAVOR query shape or ef");
            while (pushdown && bound_attr_ptr_.load(std::memory_order_acquire) != table.get()) {
                lock.unlock();
                {
                    std::unique_lock state_lock(state_mutex_);
                    std::lock_guard bind_lock(bind_mutex_);
                    if (bound_attr_ptr_.load(std::memory_order_acquire) != table.get()) {
                        if (table->num_rows != static_cast<int64_t>(favor_index_->cur_element_count.load()))
                            return expected<DataSetPtr>::Err(Status::invalid_args, "FAVOR attribute row count mismatch");
                        for (const auto& column : table->columns) {
                            if (column.second.size() != static_cast<size_t>(table->num_rows))
                                return expected<DataSetPtr>::Err(Status::invalid_args, "Invalid FAVOR attribute column");
                        }
                        bound_attr_ptr_.store(nullptr, std::memory_order_release);
                        field_id_to_attr_idx_.clear();
                        int attr_idx = 0;
                        for (const auto& [field, column] : table->columns) {
                            favor_index_->setAttributeColumn(attr_idx, column.data(), column.size());
                            field_id_to_attr_idx_.emplace(field, attr_idx++);
                        }
                        bound_attr_owner_ = table;
                        bound_attr_ptr_.store(table.get(), std::memory_order_release);
                    }
                }
                lock.lock();
            }
            if (dataset->GetDim() != dim_)
                return expected<DataSetPtr>::Err(Status::invalid_args, "FAVOR dimension changed during binding");
            std::vector<FilterConditionWithId> conditions;
            if (pushdown) {
                for (const auto& predicate : predicates->conditions) {
                    const auto it = field_id_to_attr_idx_.find(predicate.field_id);
                    if (it == field_id_to_attr_idx_.end())
                        return expected<DataSetPtr>::Err(Status::invalid_args, "Unbound FAVOR predicate field");
                    std::set<float> values;
                    if (predicate.op == FavorOp::IN)
                        values.insert(predicate.in_values.begin(), predicate.in_values.end());
                    else
                        values.insert(predicate.ref_value);
                    conditions.emplace_back(it->second, FavorOperator(predicate.op), values);
                }
            }
            auto ids = std::make_unique<int64_t[]>(static_cast<size_t>(nq) * k);
            auto distances = std::make_unique<float[]>(static_cast<size_t>(nq) * k);
            std::fill_n(ids.get(), static_cast<size_t>(nq) * k, -1);
            std::fill_n(distances.get(), static_cast<size_t>(nq) * k, std::numeric_limits<float>::max());
            Counters().executed.Increment(nq);
            if (pushdown) {
                Counters().pushdown.Increment(nq);
            }
            else if (!bitset.empty()) Counters().bitset.Increment(nq);
            auto search_one = [&](int64_t query) {
                const auto* vector = static_cast<const float*>(dataset->GetTensor()) + query * dim_;
                favor::FavorSearchPath path = favor::FavorSearchPath::Graph;
                auto results = pushdown ? favor_index_->searchKnnWithEf(
                    vector, k, ef, conditions, bitset.empty() ? nullptr : bitset.data(), bitset.size(), &path) :
                    favor_index_->searchKnnBitset(vector, k, ef, bitset.empty() ? nullptr : bitset.data(), bitset.size());
                if (pushdown) {
                    if (path == favor::FavorSearchPath::Scan) {
                        Counters().scan.Increment();
                    }
                    else Counters().graph.Increment();
                }
                std::vector<std::pair<float, favor_hnswlib::labeltype>> valid;
                while (!results.empty()) {
                    auto item = results.top();
                    results.pop();
                    if (item.second != static_cast<favor_hnswlib::labeltype>(-1) &&
                        item.second < favor_index_->cur_element_count.load()) valid.push_back(item);
                }
                // Reverse max-heap output after discarding placeholders; padding stays at the end.
                for (size_t i = 0; i < std::min(k, valid.size()); ++i) {
                    ids[query * k + i] = static_cast<int64_t>(valid[valid.size() - 1 - i].second);
                    distances[query * k + i] = valid[valid.size() - 1 - i].first;
                }
            };
            if (nq == 1) {
                search_one(0);
            } else {
                std::vector<folly::Future<folly::Unit>> futures;
                futures.reserve(nq);
                auto pool = ThreadPool::GetGlobalSearchThreadPool();
                std::exception_ptr failure;
                try {
                    for (int64_t i = 0; i < nq; ++i) futures.emplace_back(pool->push([&, i] { search_one(i); }));
                } catch (...) {
                    failure = std::current_exception();
                }
                // Drain all dispatched work before releasing arrays, captures, or the reader lock,
                // including when enqueueing a later query fails.
                for (auto& future : futures) {
                    try {
                        std::move(future).get();
                    } catch (...) {
                        if (!failure) {
                            failure = std::current_exception();
                        }
                    }
                }
                if (failure) {
                    std::rethrow_exception(failure);
                }
            }
            return GenResultDataSet(nq, k, std::move(ids), std::move(distances));
        });
    }

    Status
    Serialize(BinarySet& binset) const override {
        return GuardedCall([&]() -> Status {
            std::shared_lock lock(state_mutex_);
            if (!favor_index_) {
                return Status::empty_index;
            }
            std::ostringstream output(std::ios::out | std::ios::binary);
            favor_index_->saveIndex(output);
            const std::string bytes = output.str();
            auto data = std::shared_ptr<uint8_t[]>(new uint8_t[bytes.size()]);
            std::memcpy(data.get(), bytes.data(), bytes.size());
            binset.Append("FAVOR", std::move(data), bytes.size());
            auto dimension = std::shared_ptr<uint8_t[]>(new uint8_t[sizeof(dim_)]);
            std::memcpy(dimension.get(), &dim_, sizeof(dim_));
            binset.Append("FAVOR_DIM", std::move(dimension), sizeof(dim_));
            return Status::success;
        });
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> /*config*/) override {
        return GuardedCall([&]() -> Status {
            const auto binary = binset.GetByName("FAVOR");
            const auto dimension = binset.GetByName("FAVOR_DIM");
            if (!binary || !binary->data || binary->size <= 0 || !dimension || !dimension->data ||
                dimension->size != static_cast<int64_t>(sizeof(int64_t))) return Status::invalid_binary_set;
            int64_t dim;
            std::memcpy(&dim, dimension->data.get(), sizeof(dim));
            if (dim <= 0 || dim > std::numeric_limits<int>::max()) {
                return Status::invalid_binary_set;
            }
            std::istringstream input(std::string(reinterpret_cast<const char*>(binary->data.get()), binary->size),
                                     std::ios::in | std::ios::binary);
            return Load(input, dim);
        });
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> config) override {
        return GuardedCall([&]() -> Status {
            const auto& base = static_cast<const BaseConfig&>(*config);
            if (!base.dim.has_value() || base.dim.value() <= 0) {
                return Status::invalid_args;
            }
            std::ifstream input(filename, std::ios::binary);
            if (!input) {
                return Status::disk_file_error;
            }
            return Load(input, base.dim.value());
        });
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* /*op_context*/) const override {
        return GuardedCall([&]() -> expected<DataSetPtr> {
            std::shared_lock lock(state_mutex_);
            if (!favor_index_) {
                return expected<DataSetPtr>::Err(Status::empty_index, "FAVOR index is not loaded");
            }
            if (!dataset || dataset->GetRows() < 0 || (dataset->GetRows() != 0 && !dataset->GetIds()))
                return expected<DataSetPtr>::Err(Status::invalid_args, "Invalid FAVOR vector IDs");
            const int64_t rows = dataset->GetRows();
            if (static_cast<uint64_t>(rows) > std::numeric_limits<size_t>::max() / sizeof(float) / dim_)
                return expected<DataSetPtr>::Err(Status::invalid_args, "FAVOR vector output is too large");
            auto vectors = std::make_unique<float[]>(static_cast<size_t>(rows) * dim_);
            for (int64_t i = 0; i < rows; ++i) {
                const int64_t id = dataset->GetIds()[i];
                if (id < 0 || static_cast<size_t>(id) >= favor_index_->cur_element_count.load())
                    return expected<DataSetPtr>::Err(Status::invalid_args, "FAVOR vector ID out of range");
                std::memcpy(vectors.get() + i * dim_, favor_index_->getRawVectorByLabel(id), dim_ * sizeof(float));
            }
            return GenResultDataSet(rows, dim_, std::move(vectors));
        });
    }

    bool
    HasRawData(const std::string& /*metric_type*/) const override {
        return true;
    }

    static bool
    StaticHasRawData(const BaseConfig& /*config*/, const IndexVersion& /*version*/) {
        return true;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FavorConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return IndexEnum::INDEX_FAVOR;
    }

    int64_t
    Dim() const override {
        std::shared_lock lock(state_mutex_);
        return dim_;
    }

    int64_t
    Count() const override {
        std::shared_lock lock(state_mutex_);
        return favor_index_ ? static_cast<int64_t>(favor_index_->cur_element_count.load()) : 0;
    }

    int64_t
    Size() const override {
        std::shared_lock lock(state_mutex_);
        if (!favor_index_) {
            return 0;
        }
        size_t bytes = favor_index_->max_elements_ * favor_index_->size_data_per_element_;
        for (size_t i = 0; i < favor_index_->cur_element_count.load(); ++i)
            bytes += favor_index_->element_levels_[i] * favor_index_->size_links_per_element_;
        if (bound_attr_owner_) {
            bytes += bound_attr_owner_->columns.size() *
                     static_cast<size_t>(bound_attr_owner_->num_rows) * sizeof(float);
        }
        return static_cast<int64_t>(bytes);
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> /*cfg*/) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "FAVOR metadata is not implemented");
    }

 private:
    Status
    Load(std::istream& input, int64_t dim) {
        if (dim <= 0 || dim > std::numeric_limits<int>::max()) {
            return Status::invalid_args;
        }
        auto space = std::make_unique<favor_hnswlib::L2Space>(dim);
        auto index = std::make_unique<favor::FAVOR<float>>(space.get(), 0);
        index->loadIndex(input, space.get());
        for (size_t i = 0; i < index->cur_element_count.load(); ++i)
            if (index->getExternalLabel(i) >= index->cur_element_count.load()) {
                return Status::invalid_binary_set;
            }
        std::unique_lock lock(state_mutex_);
        favor_index_ = std::move(index);
        space_ = std::move(space);
        dim_ = dim;
        ResetBinding();
        return Status::success;
    }

    void
    ResetBinding() {
        bound_attr_ptr_.store(nullptr, std::memory_order_release);
        bound_attr_owner_.reset();
        field_id_to_attr_idx_.clear();
    }

    mutable std::shared_mutex state_mutex_;
    std::unique_ptr<favor_hnswlib::L2Space> space_;
    std::unique_ptr<favor::FAVOR<float>> favor_index_;
    int64_t dim_ = 0;
    mutable std::atomic<const FavorAttributeTable*> bound_attr_ptr_{nullptr};
    mutable std::mutex bind_mutex_;
    mutable std::unordered_map<int64_t, int> field_id_to_attr_idx_;
    mutable std::shared_ptr<const FavorAttributeTable> bound_attr_owner_;
};

KNOWHERE_SIMPLE_REGISTER_GLOBAL(FAVOR, FavorIndexNode, fp32, knowhere::feature::FLOAT32);

}  // namespace knowhere
