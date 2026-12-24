#ifndef VERILORA_UNIT_PARALLEL_HPP
#define VERILORA_UNIT_PARALLEL_HPP

#include <cstddef>
#include <functional>

namespace verilora_unit {

// Internal bounded pool. Callbacks operate on disjoint output ranges and
// must not invoke other pool operations. Errors propagate in index order.
void unit_parallel_for(std::size_t count, const std::function<void(std::size_t)>& fn);

}  // namespace verilora_unit

#endif
