#include "sha256.hpp"

#include <iostream>
#include <iterator>
#include <string>

int main() {
    const std::string input{std::istreambuf_iterator<char>(std::cin),
                            std::istreambuf_iterator<char>{}};
    std::cout << verilora_sha256::hex(verilora_sha256::hash(input)) << '\n';
}
