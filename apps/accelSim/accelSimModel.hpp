/** \file accelSimModel.hpp
 * \brief Streaming accelerometer physics and acquisition timing primitives.
 * \ingroup accelSim_files
 */
#ifndef accelSimModel_hpp
#define accelSimModel_hpp

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace MagAOX
{
namespace app
{
namespace accelSimDetail
{

constexpr double   pi                  = 3.14159265358979323846;
constexpr double   arcsecToRad         = pi / ( 180.0 * 3600.0 );
constexpr uint64_t maxCatchUp          = 8;      ///< Maximum skipped ticks advanced before a stationary restart.
constexpr double   maxOpticalAmplitude = 100;    ///< Upper limit of the independent optical disturbance amplitude.
constexpr double   accelOnlyPoleRadius = .99995; ///< Pole radius of the ACC-only modes, as the 54-58 Hz modes.

/// Parameters for one independent pair of pointing oscillators.
struct modeSpec
{
    double m_frequency;            ///< Mode frequency in Hz.
    double m_accelRms;             ///< Requested per-axis acceleration RMS in m/s^2.
    double m_r;                    ///< Pole radius, specified directly as in the reference notebook.
    double m_couplingX;            ///< Fraction of X pointing sensed by the WFS.
    double m_couplingY;            ///< Fraction of Y pointing sensed by the WFS.
    double m_opticalCoupling{ 1 }; ///< Fraction of this mode's pointing in optical tip/tilt (DM disturbance), [0,1].
};

/// Configurable physical model and empirical ADC calibration.
struct parameters
{
    double   m_fps{ 6000 };              ///< Nominal discrete sample rate in Hz.
    uint64_t m_seed{ 42 };               ///< Seed for initialization, innovations, and sensor noise.
    uint64_t m_modeSeed{ 123 };          ///< Independent seed for the fixed high-frequency population.
    double   m_leverArm{ 10 };           ///< Effective lever arm in metres.
    double   m_noisePSD{ 1e-8 };         ///< One-sided acceleration noise density.
    double   m_zero{ 2048 };             ///< ADC zero point in counts.
    double   m_voltsPerBit{ 0.0083799 }; ///< Empirical volts-per-count calibration.
    double   m_sensitivity{ 1.02 };      ///< Empirical acceleration sensitivity.
    uint64_t m_opticalSeed{ 7 };         ///< Seed of the independent optical-only disturbance.
    double   m_opticalAmplitude{ 0 };    ///< Linear scale of the independent optical disturbance; zero disables it.
    double   m_commonCoupling{ 1 };      ///< Common factor multiplying every mode's optical coupling, in [0,1].
    bool     m_accelOnly{ false };       ///< Add modes sensed by the accelerometer with no optical contribution.
    std::vector<double> m_accelOnlyFrequencies{ 50 };  ///< ACC-only mode frequencies in Hz, below Nyquist.
    std::vector<double> m_accelOnlyAmplitudes{ .005 }; ///< Per-axis acceleration RMS of each ACC-only mode, m/s^2.
    uint64_t            m_accelOnlySeed{ 11 };         ///< Seed of ACC-only mode 0; mode k uses this plus k.
    std::vector<double> m_accelOnlyPoleRadii; ///< Pole radius of each ACC-only mode; empty uses accelOnlyPoleRadius.
};

/// Stable stationary scaling and a two-sample oscillator history.
struct oscillator
{
    double m_phi1{ 0 };      ///< First AR coefficient.
    double m_phi2{ 0 };      ///< Second AR coefficient.
    double m_sigma{ 0 };     ///< Innovation standard deviation.
    double m_rho{ 0 };       ///< Stationary correlation of adjacent samples.
    double m_eta{ 1 };       ///< Stable square root of one minus squared correlation.
    double m_rms{ 0 };       ///< Requested stationary pointing RMS in arcsec.
    double m_previous1{ 0 }; ///< Most recent pointing sample.
    double m_previous2{ 0 }; ///< Previous pointing sample.

    /// Calculate coefficients and stationary innovation scaling.
    void configure( double frequency /**< [in] frequency in Hz */,
                    double r /**< [in] pole radius */,
                    double fps /**< [in] sampling frequency */,
                    double rms /**< [in] stationary pointing RMS */ );

    /// Draw a stationary joint history from two independent standard normals.
    void initialize( double z1 /**< [in] first standard normal */, double z2 /**< [in] independent standard normal */ );

    /// Advance one sample using an independent standard normal innovation.
    double step( double z /**< [in] standard normal innovation */ );
};

/// Physical and digitized quantities for one simultaneous X/Y sample.
struct sample
{
    std::array<double, 2>   m_physicalPointing{}; ///< Mechanical pointing sensed by the accelerometer in arcsec.
    std::array<double, 2>   m_pointing{};         ///< Optical tip/tilt pointing (DM disturbance) in arcsec.
    std::array<double, 2>   m_wfsPointing{};      ///< Optical pointing times the WFS couplings, without sensor noise.
    std::array<double, 2>   m_acceleration{};     ///< Acceleration including sensor noise in m/s^2.
    std::array<double, 2>   m_noise{};            ///< Sensor noise already included in m_acceleration, in m/s^2.
    std::array<uint16_t, 2> m_adc{};              ///< Clipped raw X/Y ADC counts.
};

/// One resolved mode with independent X/Y histories.
struct mode
{
    modeSpec                  m_spec;           ///< Fixed reference-model parameters.
    double                    m_accelPerArcsec; ///< Negative frequency-squared acceleration conversion.
    std::array<oscillator, 2> m_axes;           ///< Independent X and Y oscillators.
};

/// Construct the prominent modes and the notebook's 200 weak modes once.
/** The prominent modes are the notebook's 14 (11 to 300 Hz) unless \p prominent is non-empty, in which case it
 * replaces them. The weak modes' acceleration RMS is multiplied by \p weakScale; zero omits them. The optical couplings
 * are empty (all 1), one value for all modes, or one value per prominent mode in the given order (notebook order by
 * default) followed by one value shared by the 200 weak modes. Each must be in [0,1].
 */
std::vector<modeSpec> referenceModes(
    uint64_t                     seed /**< [in] mode-parameter seed */,
    const std::vector<double>   &coupling  = {} /**< [in] optical couplings */,
    const std::vector<modeSpec> &prominent = {} /**< [in] replacement prominent modes; empty keeps the notebook's 14 */,
    double                       weakScale = 1 /**< [in] weak-mode amplitude factor, >= 0 */ );

/// Convert one arcsecond of pointing to acceleration for a mode.
double accelerationFactor( double frequency /**< [in] frequency in Hz */,
                           double leverArm /**< [in] effective length in metres */ );

/// Round and clamp the calibrated ADC value before integer conversion.
uint16_t adcCounts( double            acceleration /**< [in] acceleration including noise */,
                    const parameters &config /**< [in] empirical calibration */,
                    uint64_t         &low /**< [in,out] lower clamp count */,
                    uint64_t         &high /**< [in,out] upper clamp count */ );

/// Sample-by-sample model, independent of the MagAO-X runtime.
class model
{
  public:
    parameters              m_config;          ///< Active configuration; only the acquisition thread changes it.
    std::vector<mode>       m_modes;           ///< Resolved population; storage is fixed during stepping.
    sample                  m_sample;          ///< Latest generated physical and ADC values.
    std::array<uint64_t, 2> m_clipLow{};       ///< Actual low-rail clamps, including skipped numerical ticks.
    std::array<uint64_t, 2> m_clipHigh{};      ///< Actual high-rail clamps, including skipped numerical ticks.
    uint64_t                m_ticks{ 0 };      ///< Generated numerical ticks, independent of publications.
    double                  m_noiseSigma{ 0 }; ///< Noise standard deviation for the nominal sample rate.

    /// Initialize configuration, resolved modes, random generator, and stationary histories.
    void configure( const parameters            &config /**< [in] physical configuration */,
                    const std::vector<modeSpec> &specs /**< [in] resolved vibration modes */ );

    /// Check whether a nominal rate supports all retained modes.
    bool validRate( double fps /**< [in] candidate rate */ ) const;

    /// Apply a new nominal rate and draw new stationary histories without reseeding.
    void setRate( double fps /**< [in] validated nominal rate */ );

    /// Redraw histories in stationarity, retaining the population and RNG progression.
    void restart();

    /// Generate one pair without allocating or accessing external interfaces.
    const sample &step();

    /// Advance skipped ticks, or restart for a gap exceeding maxCatchUp, then generate one current pair.
    bool advance( uint64_t skipped /**< [in] skipped nominal publication opportunities */ );

  private:
    std::mt19937_64                  m_rng;            ///< Reproducible generator owned by the model.
    std::normal_distribution<double> m_normal{ 0, 1 }; ///< Independent standard-normal draws.

    /// Optical-only realization of the same population with its own generator; stepped only for a positive amplitude.
    std::vector<mode>                m_optical;
    std::mt19937_64                  m_opticalRng;            ///< Generator of the independent optical disturbance.
    std::normal_distribution<double> m_opticalNormal{ 0, 1 }; ///< Standard-normal draws of m_opticalRng.

    /// ACC-only modes, empty unless enabled; their own generators keep the other realizations unchanged.
    std::vector<mode>                             m_accelOnly;
    std::vector<std::mt19937_64>                  m_accelOnlyRng;    ///< One generator per ACC-only mode.
    std::vector<std::normal_distribution<double>> m_accelOnlyNormal; ///< Standard-normal draws of each generator.
};

/// Absolute monotonic pacing with fractional-nanosecond period accumulation.
struct schedule
{
    int64_t  m_epoch{ 0 };  ///< Monotonic epoch in nanoseconds.
    uint64_t m_next{ 1 };   ///< Next nominal tick relative to epoch.
    double   m_fps{ 6000 }; ///< Nominal sampling frequency.

    /// Establish a new pacing epoch.
    void reset( int64_t now /**< [in] monotonic nanoseconds */, double fps /**< [in] nominal sampling frequency */ );

    /// Return the next absolute deadline, rounding only the accumulated interval.
    int64_t deadline() const;

    /// Consume the latest due tick and return the number of older ticks skipped.
    uint64_t consume( int64_t now /**< [in] monotonic acquisition time, at or after deadline */ );
};

/// Continuous accelerometer clock steered by a separate WFS phase reference.
/** Phase offsets remain bounded relative to the nominal epoch, preserving the long-term requested rate.
 * Source counter progress is never converted into accelerometer publication opportunities.
 */
struct phaseClock
{
    int64_t  m_epoch{ 0 }, m_deadline{ 0 }; ///< Nominal epoch and frozen next acquisition deadline [ns].
    uint64_t m_next{ 1 };                   ///< Next accelerometer tick, independent of source frames.
    double   m_period{ 0 };                 ///< Requested accelerometer period [ns].
    double   m_applied{ 0 }, m_target{ 0 }; ///< Bounded applied and desired clock phase offsets [ns].
    double   m_budget{ 0 };                 ///< Maximum phase adjustment per future interval [ns].
    uint64_t m_producer{ 0 }, m_delta{ 0 }, m_referenceCounter{ 0 }; ///< Source counter accounting and phase anchor.
    int64_t  m_arrival{ 0 };                              ///< Last unique source arrival on the monotonic clock.
    double   m_sourcePeriod{ 0 }, m_referencePeriod{ 0 }; ///< Measured cadence and fixed phase-unwrapping cadence [ns].
    double   m_modelDelay{ 0 }, m_delay{ 0 };             ///< Wrapped latency model and requested phase [ns].
    bool     m_haveProducer{ false }, m_haveArrival{ false }, m_valid{ false }; ///< Counter, cadence, phase validity.

    /// Reset only the sampling schedule and timing history, retaining consumed source-counter history.
    void reset( int64_t now /**< [in] monotonic epoch [ns] */, double fps /**< [in] accelerometer rate [Hz] */ );

    /// Consume a unique source counter and update the bounded target phase, without moving the pending deadline.
    bool reference( uint64_t producer /**< [in] source counter */,
                    int64_t  now /**< [in] monotonic arrival [ns] */,
                    double   alpha /**< [in] cadence EMA coefficient */,
                    double   latency /**< [in] sum of configured WFS latency terms [ns] */,
                    double   postDelay /**< [in] signed phase offset [ns] */,
                    double   referenceFps /**< [in] nominal WFS rate; zero learns the first measured period */ );

    /// Clear lock/cadence and freeze the last applied phase while continuing the accelerometer clock.
    void invalidate( bool forgetProducer = false /**< [in] source replacement invalidates counter identity */ );

    /// True when a previously seen source has exceeded the configured silence timeout.
    bool expired( int64_t now /**< [in] monotonic time [ns] */,
                  int64_t timeout /**< [in] maximum silence [ns] */ ) const;

    /// Return the frozen deadline; references alone cannot cause a publication.
    int64_t deadline() const;

    /// Account for elapsed accelerometer ticks and slew only the following interval, with a minimum half-period gap.
    uint64_t consume( int64_t now /**< [in] actual acquisition time [ns] */,
                      double  slew /**< [in] maximum correction as a fraction of an accelerometer period */,
                      double  headroom /**< [in] available service/guard headroom [ns] */ );
};

/// Indexed form of the unchanged mcp3208Ctrl timingDiag interface.
enum timingIndex
{
    readLatency,
    delay,
    delayTarget,
    delayApplied,
    delayModel,
    phaseError,
    lock,
    delayBudget,
    service,
    capped,
    latencyError,
    semaphorePeriod,
    channelReadout,
    triggerInterval,
    triggerTime,
    frameSequence,
    received,
    written,
    dropped,
    gapCount,
    producerId,
    producerDelta,
    modeCode,
    timingCount
};

/// Worker-owned diagnostic values and a copy transferred to the app loop.
struct diagnostics
{
    std::array<double, timingCount> m_timing{};     ///< Compatible timingDiag values, in microseconds where named.
    uint64_t                        m_skipped{ 0 }; ///< Nominal opportunities omitted from publication.
    uint64_t                m_discontinuities{ 0 }; ///< Stationary restarts after gaps, rate changes, or source resets.
    uint64_t                m_late{ 0 };            ///< Acquisitions later than their intended deadlines.
    double                  m_maxLateUs{ 0 };       ///< Largest measured monotonic lateness.
    double                  m_cadenceRatio{ 0 };    ///< Measured source period divided by the nominal model period.
    std::array<uint64_t, 2> m_low{}, m_high{};      ///< ADC rail clamps in published accelerometer measurements.
    double                  m_lastLateUs{ 0 };      ///< Lateness of the latest synchronized acquisition [us].
    double                  m_windowLateUs{ 0 };    ///< Largest lateness since the latest WFS reference [us].
    double                  m_previousLateUs{ 0 };  ///< Largest lateness over the previous complete WFS period [us].
    bool                    m_lockPhase{ false };   ///< Phase criterion of delay_lock.
    bool                    m_lockTiming{ false };  ///< Acquisition-timing criterion of delay_lock.
    double m_timerSlackNs{ -1 };            ///< Effective timer slack of the acquisition thread; -1 when unavailable.
    int    m_policy{ -1 }, m_priority{ 0 }; ///< Scheduling policy and priority of the acquisition thread.

    /// Wrap the signed applied/model phase difference to the hardware interval (-T/2,T/2].
    void updatePhaseError();

    /// Update trigger predictions only after a positive source period has been measured.
    void updateTrigger( int64_t  arrival /**< [in] monotonic arrival nanoseconds */,
                        int64_t &previous /**< [in,out] last valid prediction, zero until initialized */ );

    /// Clear synchronization measurements on outage without erasing lifetime accounting.
    void invalidateSync( double postDelay /**< [in] configured phase offset in microseconds */ );

    /// Record the lateness of one synchronized acquisition in the current WFS-period window.
    void acquisitionLate( double us /**< [in] acquisition time minus its deadline [us] */ );

    /// Close the lateness window at a WFS reference; the completed window qualifies the following period.
    void closeLateWindow();

    /// Evaluate delay_lock: the phase thresholds applied to the clock phase error and, coherently, to the largest
    /// acquisition lateness of the current and previous WFS periods.
    void updateLock( double absolute /**< [in] absolute threshold [us] */,
                     double fraction /**< [in] fraction of the WFS period */ );
};

inline void diagnostics::updatePhaseError()
{
    const double period = m_timing[semaphorePeriod];
    double       error  = 0;
    if( period > 0 )
    {
        double applied = std::fmod( m_timing[delayApplied], period );
        double model   = std::fmod( m_timing[delayModel], period );
        if( applied < 0 )
            applied += period;
        if( model < 0 )
            model += period;
        error = applied - model;
        if( error <= -.5 * period )
            error += period;
        else if( error > .5 * period )
            error -= period;
    }
    m_timing[phaseError] = error;
}

inline void diagnostics::updateTrigger( int64_t arrival, int64_t &previous )
{
    if( m_timing[semaphorePeriod] <= 0 )
    {
        m_timing[triggerInterval] = 0;
        m_timing[triggerTime]     = 0;
        return;
    }
    const int64_t prediction  = arrival + int64_t( std::llround( m_timing[delayTarget] * 1000 ) );
    m_timing[triggerInterval] = previous ? std::max( 0.0, ( prediction - previous ) / 1000.0 ) : 0;
    m_timing[triggerTime]     = std::max( 0.0, m_timing[delayTarget] );
    previous                  = prediction;
}

inline void diagnostics::invalidateSync( double postDelay )
{
    std::fill( m_timing.begin(), m_timing.begin() + frameSequence, 0 );
    m_timing[delayTarget]   = postDelay;
    m_timing[producerDelta] = 0;
    m_cadenceRatio          = 0;
    m_windowLateUs = m_previousLateUs = 0;
    m_lockPhase = m_lockTiming = false;
}

inline void diagnostics::acquisitionLate( double us )
{
    m_lastLateUs   = us;
    m_windowLateUs = std::max( m_windowLateUs, us );
}

inline void diagnostics::closeLateWindow()
{
    m_previousLateUs = m_windowLateUs;
    m_windowLateUs   = 0;
}

inline void diagnostics::updateLock( double absolute, double fraction )
{
    const double period = m_timing[semaphorePeriod];
    auto         within = [&]( double value ) { return value <= absolute && value <= fraction * period; };
    m_lockPhase         = within( std::abs( m_timing[phaseError] ) );
    m_lockTiming        = within( std::max( m_windowLateUs, m_previousLateUs ) );
    m_timing[lock]      = m_lockPhase && m_lockTiming ? 1 : 0;
}

inline void oscillator::configure( double frequency, double r, double fps, double rms )
{
    if( !std::isfinite( frequency ) || !std::isfinite( r ) || !std::isfinite( fps ) || !std::isfinite( rms ) ||
        frequency <= 0 || fps <= 0 || frequency >= fps / 2 || r < 0 || r >= 1 || rms < 0 )
        throw std::invalid_argument( "invalid AR(2) parameters" );
    const double omega = 2 * pi * frequency / fps;
    const double d     = ( 1 - r ) * ( 1 + r );
    const double sine  = std::sin( omega );
    const double b     = d * d + 4 * r * r * sine * sine;
    m_phi1             = 2 * r * std::cos( omega );
    m_phi2             = -r * r;
    m_sigma            = rms * std::sqrt( d * b / ( 1 + r * r ) );
    m_rho              = m_phi1 / ( 1 + r * r );
    m_eta              = std::sqrt( b ) / ( 1 + r * r );
    m_rms              = rms;
    if( !std::isfinite( m_sigma ) )
        throw std::invalid_argument( "AR(2) scaling overflow" );
}

inline void oscillator::initialize( double z1, double z2 )
{
    m_previous1 = m_rms * z1;
    m_previous2 = m_rms * ( m_rho * z1 + m_eta * z2 );
}

inline double oscillator::step( double z )
{
    const double value = m_phi1 * m_previous1 + m_phi2 * m_previous2 + m_sigma * z;
    m_previous2        = m_previous1;
    m_previous1        = value;
    return value;
}

inline double accelerationFactor( double frequency, double leverArm )
{
    return -( 2 * pi * frequency ) * ( 2 * pi * frequency ) * leverArm * arcsecToRad;
}

inline std::vector<modeSpec> referenceModes( uint64_t                     seed,
                                             const std::vector<double>   &coupling,
                                             const std::vector<modeSpec> &prominent,
                                             double                       weakScale )
{
    std::vector<modeSpec>                  specs{ { 11, .00025, .9999999, .05, .05 },
                                                  { 14, .00025, .9999999, .05, .05 },
                                                  { 17, .00025, .9999999, .05, .05 },
                                                  { 20, .00025, .9999999, .05, .05 },
                                                  { 25, .00025, .9999999, .05, .05 },
                                                  { 28, .002, .99999, 1, 1 },
                                                  { 54, .002, .99995, 1, 1 },
                                                  { 56, .001, .99995, 1, 1 },
                                                  { 58, .002, .99995, 1, 1 },
                                                  { 75, .0008, .9998, 1, 1 },
                                                  { 85, .0008, .9998, 1, 1 },
                                                  { 120, .008, .998, 1, 1 },
                                                  { 220, .015, .996, 1, 1 },
                                                  { 300, .018, .995, 1, 1 } };
    if( !prominent.empty() )
    {
        specs = prominent;
    }
    const size_t numProminent = specs.size();
    if( coupling.size() > 1 && coupling.size() != numProminent + 1 )
    {
        throw std::invalid_argument( "optical coupling needs 0, 1, or one value per prominent mode plus one" );
    }
    if( !( weakScale >= 0 ) || !std::isfinite( weakScale ) )
    {
        throw std::invalid_argument( "weak-mode scale must be finite and >= 0" );
    }
    std::mt19937_64                        rng( seed );
    std::uniform_real_distribution<double> frequency( 100, 900 ), amplitude( .0005, .002 );
    std::array<double, 200>                frequencies;
    for( auto &f : frequencies )
        f = frequency( rng );
    for( double f : frequencies )
    {
        if( weakScale == 0 )
        {
            break;
        }

        const double envelope = std::exp( -.5 * std::pow( ( f - 250 ) / 250, 2 ) );
        specs.push_back(
            { f, weakScale * amplitude( rng ) * ( .5 + 2 * envelope ), .998 - ( f - 100 ) / 800 * .006, .01, .01 } );
    }
    for( size_t n = 0; n < specs.size() && !coupling.empty(); ++n ) // Prominent modes precede the weak population.
        specs[n].m_opticalCoupling = coupling[coupling.size() == 1 ? 0 : std::min( n, numProminent )];
    std::sort( specs.begin(),
               specs.end(),
               []( const modeSpec &a, const modeSpec &b ) { return a.m_frequency < b.m_frequency; } );
    return specs;
}

inline uint16_t adcCounts( double acceleration, const parameters &config, uint64_t &low, uint64_t &high )
{
    const double value = config.m_zero + acceleration * config.m_sensitivity / config.m_voltsPerBit;
    if( !std::isfinite( value ) )
        throw std::runtime_error( "nonfinite simulated ADC value" );
    const double rounded = std::round( value );
    if( rounded < 0 )
        ++low;
    if( rounded > 4095 )
        ++high;
    return static_cast<uint16_t>( std::clamp( rounded, 0.0, 4095.0 ) );
}

inline void model::configure( const parameters &config, const std::vector<modeSpec> &specs )
{
    if( !std::isfinite( config.m_leverArm ) || config.m_leverArm <= 0 || !std::isfinite( config.m_noisePSD ) ||
        config.m_noisePSD < 0 || !std::isfinite( config.m_zero ) || !std::isfinite( config.m_voltsPerBit ) ||
        config.m_voltsPerBit <= 0 || !std::isfinite( config.m_sensitivity ) || config.m_sensitivity <= 0 ||
        !( config.m_opticalAmplitude >= 0 && config.m_opticalAmplitude <= maxOpticalAmplitude ) ||
        !( config.m_commonCoupling >= 0 && config.m_commonCoupling <= 1 ) ||
        ( config.m_accelOnly && ( config.m_accelOnlyFrequencies.empty() ||
                                  config.m_accelOnlyFrequencies.size() != config.m_accelOnlyAmplitudes.size() ||
                                  ( !config.m_accelOnlyPoleRadii.empty() &&
                                    config.m_accelOnlyPoleRadii.size() != config.m_accelOnlyFrequencies.size() ) ) ) )
    {
        throw std::invalid_argument( "invalid physical/ADC/optical configuration" );
    }
    m_config = config;
    m_modes.clear();
    for( const auto &spec : specs )
    {
        const double factor = accelerationFactor( spec.m_frequency, config.m_leverArm );
        if( !std::isfinite( factor ) || factor >= 0 || !std::isfinite( spec.m_accelRms ) || spec.m_accelRms < 0 ||
            !std::isfinite( spec.m_couplingX ) || !std::isfinite( spec.m_couplingY ) ||
            !( spec.m_opticalCoupling >= 0 && spec.m_opticalCoupling <= 1 ) )
            throw std::invalid_argument( "invalid vibration mode" );
        m_modes.push_back( { spec, factor, {} } );
    }
    m_optical = m_modes; // Always allocated so the amplitude can change at runtime without allocation or restart.
    m_accelOnly.clear();
    m_accelOnlyRng.clear();
    m_accelOnlyNormal.clear();
    for( size_t k = 0; config.m_accelOnly && k < config.m_accelOnlyFrequencies.size(); ++k )
    {
        const double frequency = config.m_accelOnlyFrequencies[k], amplitude = config.m_accelOnlyAmplitudes[k];
        if( !( frequency > 0 ) || !( amplitude >= 0 ) || !std::isfinite( amplitude ) ) // Nyquist: setRate below.
            throw std::invalid_argument( "invalid ACC-only mode" );
        const double r = config.m_accelOnlyPoleRadii.empty() ? accelOnlyPoleRadius : config.m_accelOnlyPoleRadii[k];
        m_accelOnly.push_back(
            { { frequency, amplitude, r, 0, 0, 0 }, accelerationFactor( frequency, config.m_leverArm ), {} } );
        m_accelOnlyRng.emplace_back( config.m_accelOnlySeed + k );
        m_accelOnlyNormal.emplace_back( 0, 1 );
    }
    m_rng.seed( config.m_seed );
    m_normal.reset();
    m_opticalRng.seed( config.m_opticalSeed );
    m_opticalNormal.reset();
    m_clipLow  = {};
    m_clipHigh = {};
    m_ticks    = 0;
    m_sample   = {};
    setRate( config.m_fps );
}

inline bool model::validRate( double fps ) const
{
    if( !std::isfinite( fps ) || fps <= 0 || fps > 10000 )
        return false;
    for( const auto *modes : { &m_modes, &m_accelOnly } )
        for( const auto &mode : *modes )
            if( mode.m_spec.m_frequency >= fps / 2 )
                return false;
    return true;
}

inline void model::setRate( double fps )
{
    if( !validRate( fps ) )
        throw std::invalid_argument( "sample rate must be positive, <=10000 and above mode Nyquist" );
    const double sigma = std::sqrt( m_config.m_noisePSD * fps / 2 );
    if( !std::isfinite( sigma ) )
        throw std::invalid_argument( "sensor noise overflow" );
    for( auto *modes : { &m_modes, &m_optical, &m_accelOnly } )
        for( auto &mode : *modes )
            for( auto &axis : mode.m_axes )
                axis.configure(
                    mode.m_spec.m_frequency, mode.m_spec.m_r, fps, mode.m_spec.m_accelRms / -mode.m_accelPerArcsec );
    m_config.m_fps = fps;
    m_noiseSigma   = sigma;
    restart();
}

inline void model::restart()
{
    for( auto &mode : m_modes )
        for( auto &axis : mode.m_axes )
        {
            const double z1 = m_normal( m_rng );
            const double z2 = m_normal( m_rng );
            axis.initialize( z1, z2 );
        }
    for( auto &mode : m_optical )
        for( auto &axis : mode.m_axes )
        {
            const double z1 = m_opticalNormal( m_opticalRng );
            const double z2 = m_opticalNormal( m_opticalRng );
            axis.initialize( z1, z2 );
        }
    for( size_t k = 0; k < m_accelOnly.size(); ++k )
        for( auto &axis : m_accelOnly[k].m_axes )
        {
            const double z1 = m_accelOnlyNormal[k]( m_accelOnlyRng[k] );
            const double z2 = m_accelOnlyNormal[k]( m_accelOnlyRng[k] );
            axis.initialize( z1, z2 );
        }
}

inline const sample &model::step()
{
    m_sample = {};
    for( auto &mode : m_modes )
    {
        for( size_t axis = 0; axis < 2; ++axis )
        {
            const double pointing = mode.m_axes[axis].step( m_normal( m_rng ) );
            const double optical  = pointing * mode.m_spec.m_opticalCoupling * m_config.m_commonCoupling;
            m_sample.m_physicalPointing[axis] += pointing;
            m_sample.m_pointing[axis] += optical;
            m_sample.m_wfsPointing[axis] += optical * ( axis == 0 ? mode.m_spec.m_couplingX : mode.m_spec.m_couplingY );
            m_sample.m_acceleration[axis] += mode.m_accelPerArcsec * pointing;
        }
    }
    if( m_config.m_opticalAmplitude > 0 ) // Optical only, unsensed by the accelerometer; advances only while enabled.
        for( auto &mode : m_optical )
            for( size_t axis = 0; axis < 2; ++axis )
            {
                const double optical =
                    m_config.m_opticalAmplitude * mode.m_axes[axis].step( m_opticalNormal( m_opticalRng ) );
                m_sample.m_pointing[axis] += optical;
                m_sample.m_wfsPointing[axis] +=
                    optical * ( axis == 0 ? mode.m_spec.m_couplingX : mode.m_spec.m_couplingY );
            }
    for( size_t k = 0; k < m_accelOnly.size(); ++k ) // Mechanical motion sensed by the accelerometer only.
        for( size_t axis = 0; axis < 2; ++axis )
        {
            const double pointing = m_accelOnly[k].m_axes[axis].step( m_accelOnlyNormal[k]( m_accelOnlyRng[k] ) );
            m_sample.m_physicalPointing[axis] += pointing;
            m_sample.m_acceleration[axis] += m_accelOnly[k].m_accelPerArcsec * pointing;
        }
    for( size_t axis = 0; axis < 2; ++axis )
    {
        m_sample.m_noise[axis] = m_noiseSigma * m_normal( m_rng );
        m_sample.m_acceleration[axis] += m_sample.m_noise[axis];
        if( !std::isfinite( m_sample.m_pointing[axis] ) || !std::isfinite( m_sample.m_wfsPointing[axis] ) )
            throw std::runtime_error( "nonfinite simulated pointing" );
        m_sample.m_adc[axis] = adcCounts( m_sample.m_acceleration[axis], m_config, m_clipLow[axis], m_clipHigh[axis] );
    }
    ++m_ticks;
    return m_sample;
}

inline bool model::advance( uint64_t skipped )
{
    const bool discontinuity = skipped > maxCatchUp;
    if( discontinuity )
        restart();
    else
        for( uint64_t tick = 0; tick < skipped; ++tick )
            step();
    step();
    return discontinuity;
}

inline void schedule::reset( int64_t now, double fps )
{
    if( !std::isfinite( fps ) || fps <= 0 || fps > 10000 )
        throw std::invalid_argument( "invalid schedule rate" );
    m_epoch = now;
    m_next  = 1;
    m_fps   = fps;
}

inline int64_t schedule::deadline() const
{
    return m_epoch + static_cast<int64_t>( std::llround( m_next * ( 1e9 / m_fps ) ) );
}

inline uint64_t schedule::consume( int64_t now )
{
    if( now < deadline() )
        throw std::logic_error( "sample before deadline" );
    const uint64_t latest =
        std::max( m_next, static_cast<uint64_t>( std::floor( ( now - m_epoch + .5 ) * m_fps / 1e9 ) ) );
    const uint64_t skipped = latest - m_next;
    m_next                 = latest + 1;
    return skipped;
}

inline void phaseClock::reset( int64_t now, double fps )
{
    schedule validated;
    validated.reset( now, fps );
    m_epoch   = now;
    m_period  = 1e9 / fps;
    m_next    = 1;
    m_applied = m_target = m_budget = 0;
    m_deadline                      = validated.deadline();
    invalidate();
}

inline void phaseClock::invalidate( bool forgetProducer )
{
    m_haveArrival = m_valid = false;
    m_sourcePeriod = m_referencePeriod = m_modelDelay = m_delay = 0;
    m_target                                                    = m_applied;
    m_delta                                                     = 0;
    if( forgetProducer )
        m_haveProducer = false;
}

inline bool phaseClock::reference(
    uint64_t producer, int64_t now, double alpha, double latency, double postDelay, double referenceFps )
{
    if( m_haveProducer && producer == m_producer )
        return false;
    if( m_haveProducer && producer < m_producer )
        invalidate( true );
    m_delta        = m_haveProducer ? producer - m_producer : 0;
    m_producer     = producer;
    m_haveProducer = true; // Commit source accounting independently of sampling/cancellation.
    if( !m_haveArrival )
    {
        m_arrival     = now;
        m_haveArrival = true;
        return true;
    }
    const double elapsed = double( now - m_arrival );
    m_arrival            = now;
    if( elapsed <= 0 || !m_delta )
        return true;
    const double measured = elapsed / m_delta;
    m_sourcePeriod        = m_sourcePeriod > 0 ? alpha * measured + ( 1 - alpha ) * m_sourcePeriod : measured;
    if( !m_valid )
    {
        m_referencePeriod  = referenceFps > 0 ? 1e9 / referenceFps : m_sourcePeriod;
        m_referenceCounter = producer;
    }
    const auto wrap = []( double value, double period )
    {
        const double result = std::fmod( value, period );
        return result < 0 ? result + period : result;
    };
    m_modelDelay = wrap( .5 * m_sourcePeriod - latency, m_sourcePeriod );
    m_delay      = wrap( m_modelDelay + postDelay, m_sourcePeriod );
    // Subtract full WFS cycles before projecting onto the accelerometer lattice. Without this
    // fractional-cycle accounting, snapping every WFS trigger biases non-integer output rates.
    const double origin =
        double( now - m_epoch ) + m_delay - double( producer - m_referenceCounter ) * m_referencePeriod;
    m_target = wrap( origin + .5 * m_period, m_period ) - .5 * m_period;
    m_valid  = true;
    return true;
}

inline bool phaseClock::expired( int64_t now, int64_t timeout ) const
{
    return m_haveArrival && now - m_arrival >= timeout;
}

inline int64_t phaseClock::deadline() const
{
    return m_deadline;
}

inline uint64_t phaseClock::consume( int64_t now, double slew, double headroom )
{
    if( now < m_deadline )
        throw std::logic_error( "sample before phase-clock deadline" );
    const uint64_t latest =
        std::max( m_next, static_cast<uint64_t>( std::floor( ( now - m_epoch - m_applied + .5 ) / m_period ) ) );
    const uint64_t skipped = latest - m_next;
    m_next                 = latest + 1;
    m_budget               = std::min( slew * m_period, std::max( 0.0, headroom ) );
    m_applied += std::clamp( m_target - m_applied, -m_budget, m_budget );
    m_deadline = std::max( m_epoch + int64_t( std::llround( m_next * m_period + m_applied ) ),
                           now + int64_t( std::llround( .5 * m_period ) ) );
    return skipped;
}

} // namespace accelSimDetail
} // namespace app
} // namespace MagAOX
#endif
