#pragma once

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace knowhere {

enum class FavorOp : uint8_t {
    EQ = 0,
    NE = 1,
    GT = 2,
    LT = 3,
    GE = 4,
    LE = 5,
    IN = 6,
};

struct FavorCondition {
    int64_t field_id = 0;
    FavorOp op = FavorOp::EQ;
    float ref_value = 0.0f;
    std::vector<float> in_values;
};

struct FavorPredicateSet {
    std::vector<FavorCondition> conditions;
};

struct FavorAttributeTable {
    int64_t num_rows = 0;
    // field_id -> contiguous float values of length num_rows
    std::unordered_map<int64_t, std::vector<float>> columns;
};

}  // namespace knowhere
