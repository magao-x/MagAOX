/** \file accelSimOutput.hpp
 * \brief Select and average published ADC counts without changing the simulated physical state.
 * \ingroup accelSim_files
 */
#ifndef accelSimOutput_hpp
#define accelSimOutput_hpp

#include "accelSimModel.hpp"

namespace MagAOX
{
namespace app
{
namespace accelSimDetail
{

constexpr int maxAverage = 16; ///< Most samples averaged into one published frame, as mcp3208Ctrl's accel.average.

/// Select the acquired pair or calibrated zero-acceleration counts; never change the model or its clamp counters.
std::array<uint16_t, 2> adcOutput( const sample     &value /**< [in] Acquired physical/ADC sample. */,
                                   const parameters &config /**< [in] Validated startup ADC calibration. */,
                                   bool              zeroOutput = false /**< [in] Replace only the published pair. */ );

inline std::array<uint16_t, 2> adcOutput( const sample &value, const parameters &config, bool zeroOutput )
{
    if( !zeroOutput )
    {
        return value.m_adc;
    }

    uint64_t   low = 0, high = 0;
    const auto zero = adcCounts( 0, config, low, high );
    return { zero, zero };
}

/// Rounded mean of the X/Y counts of \p count samples, as mcp3208Ctrl publishes an averaged frame.
std::array<uint16_t, 2> averageCounts( const std::array<uint32_t, 2> &sums /**< [in] per-channel sums of the counts */,
                                       int count /**< [in] samples summed, in [1, maxAverage] */ );

inline std::array<uint16_t, 2> averageCounts( const std::array<uint32_t, 2> &sums, int count )
{
    const uint32_t n = static_cast<uint32_t>( count );
    return { static_cast<uint16_t>( ( sums[0] + n / 2 ) / n ), static_cast<uint16_t>( ( sums[1] + n / 2 ) / n ) };
}

} // namespace accelSimDetail
} // namespace app
} // namespace MagAOX
#endif // accelSimOutput_hpp
