#pragma once

#include <algorithm>
#include <limits>

#include "knowhere/comp/index_param.h"
#include "knowhere/config.h"
#include "knowhere/utils.h"

namespace knowhere {

class FavorConfig : public BaseConfig {
 public:
    CFG_INT M;
    CFG_INT efConstruction;
    CFG_INT ef;

    KNOWHERE_DECLARE_CONFIG(FavorConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(M).set_default(16).set_range(2, 2048).for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(efConstruction)
            .set_default(200)
            .set_range(1, std::numeric_limits<CFG_INT::value_type>::max())
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(ef)
            .allow_empty_without_default()
            .set_range(1, std::numeric_limits<CFG_INT::value_type>::max())
            .for_search();
    }

    Status
    CheckAndAdjust(PARAM_TYPE type, std::string* err_msg) override {
        if (!metric_type.has_value() || !IsMetricType(metric_type.value(), metric::L2)) {
            return HandleError(err_msg, "FAVOR supports only L2", Status::invalid_metric_type);
        }
        if (type == PARAM_TYPE::SEARCH) {
            if (!ef.has_value()) {
                ef = std::max(k.value(), 16);
            } else if (ef.value() < k.value()) {
                return HandleError(err_msg, "FAVOR ef must be at least k", Status::out_of_range_in_json);
            }
        }
        return Status::success;
    }
};

}  // namespace knowhere
