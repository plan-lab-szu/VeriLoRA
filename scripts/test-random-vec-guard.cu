#include "fr-tensor.cuh"

#include <iostream>
#include <stdexcept>

int main() {
    try {
        random_vec(1);
    } catch (const std::runtime_error&) {
        std::cout << "FS_RANDOM_GUARD_ACCEPT\n";
        return 0;
    }
    std::cerr << "FS_RANDOM_GUARD_REJECT\n";
    return 1;
}
