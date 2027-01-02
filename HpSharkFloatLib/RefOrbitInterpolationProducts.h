#pragma once

#include "Arithmetic.h"

#include <cstdint>
#include <memory>

namespace HpShark::NTT {

// Exact products of two independent MPIR/GMP significands for endpoint
// interpolation. No orbit state, polynomial coefficients or error estimates
// cross this interface. The owning lane retains the scratch between terms.
// Other lanes and ineligible operands use the host implementation.
class InterpolationProducts {
public:
    InterpolationProducts();
    ~InterpolationProducts();
    InterpolationProducts(const InterpolationProducts &) = delete;
    InterpolationProducts &operator=(const InterpolationProducts &) = delete;

    void Multiply(mpf_ptr out, mpf_srcptr left, mpf_srcptr right);
    uint64_t
    DeviceProducts() const
    {
        return m_DeviceProducts;
    }

private:
    class Storage;
    std::unique_ptr<Storage> m_Storage;
    uint64_t m_DeviceProducts{};
};

} // namespace HpShark::NTT
