/** \file upsMonitor.hpp
 * \brief Poll NUT and publish UPS measurements, telemetry and operating events.
 */
#ifndef app_upsMonitor_hpp
#define app_upsMonitor_hpp

#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <utility>
#include <vector>

#include "../../magaox_git_version.h"
#include "upsMonitorParsers.hpp"

namespace MagAOX
{
namespace app
{

/// Monitor one UPS through the read-only NUT client.
class upsMonitor : public MagAOXApp<true>, public dev::telemeter<upsMonitor>
{
    friend class dev::telemeter<upsMonitor>;

    /// Standard telemetry lifecycle and scheduling.
    using telemeterT = dev::telemeter<upsMonitor>;

  public:
    /// Construct the app and expose its build identity.
    upsMonitor();

    /// Release the app and its owned command.
    ~upsMonitor() noexcept override = default;

    /// Register UPS query and telemetry settings.
    void setupConfig() override;

    /// Load and validate query and telemetry settings.
    void loadConfig() override;

    /// Register the read-only INDI properties and start telemetry.
    int appStartup() override;

    /// Poll when due and service periodic telemetry.
    int appLogic() override;

    /// Clean up the owned subprocess and telemetry.
    int appShutdown() override;

  protected:
    /// Monotonic time source for polling and startup grace.
    using clockT = std::chrono::steady_clock;

    /// Configured NUT target, including the optional host.
    std::string m_target;

    /// Configured absolute path to the read-only client.
    std::string m_upsc{ "/usr/bin/upsc" };

    /// Minimum interval between poll starts, in seconds.
    double m_interval{ 2 };

    /// Limit for one command, in seconds.
    double m_timeout{ 1 };

    /// Subprocess owned by the app loop.
    sys::boundedCommand m_command;

    /// Last poll start, unset before the first attempt.
    std::optional<clockT::time_point> m_lastPoll;

    /// First boot-time WAIT, unset until NUT reports it.
    std::optional<clockT::time_point> m_waitSince;

    /// Latest sample, including explicit invalidation during an outage.
    std::optional<telem_ups::sampleT> m_sample;

    /// Most recent confirmed UPS status used to detect condition changes.
    std::string m_confirmedStatus;

    /// Most recent confirmed UPS alarm text used to detect condition changes.
    std::string m_confirmedAlarm;

    /// Battery episode awaiting a confirmed return to AC.
    bool m_onBattery{ false };

    /// True after the current data outage has been reported.
    bool m_outageReported{ false };

    /// Last present cumulative count, held across missing samples.
    std::optional<uint64_t> m_transfers;

    /// Most recent confirmed power event for audibleAlerts personality rules.
    pcf::IndiProperty m_indiP_powerEvent;

    /// Live UPS status, alarm, input quality, battery health, self-test result and poll error.
    pcf::IndiProperty m_indiP_upsStatus;

    /// Live numeric properties in the telemetry metric inventory order.
    std::array<pcf::IndiProperty, telem_ups::metricCount> m_indiP_measurements;

    /// Text elements in the order used to publish the UPS status vector.
    static inline const std::vector<std::string> statusElements{
        "status", "alarm", "input_quality", "battery_lifetime_status", "self_test_result", "error" };

    /// Numeric INDI value for a missing measurement. The property state indicates availability.
    static constexpr double unavailableMeasurement = -1;

    /// Validate the UPS configuration and load telemetry settings.
    int loadConfigImpl( appConfigurator &cfg /**< [in] UPS and telemetry settings */ );

    /// Register the read-only status, measurements and power-event properties.
    int registerIndiProperties();

    /// Run one query when due.
    void poll( clockT::time_point now /**< [in] monotonic time at poll dispatch */ );

    /// Apply a completed query to the live and previously confirmed states.
    void accept( const sys::boundedCommand::result &result /**< [in] completed upsc command */,
                 clockT::time_point                 now /**< [in] monotonic time at completion */ );

    /// Invalidate live measurements and report the start of an outage once.
    void unavailable( std::string reason /**< [in] cause of unavailable data */,
                      bool        grace = false /**< [in] whether startup WAIT is still within its grace period */ );

    /// Log newly active or cleared conditions and publish confirmed power events.
    void notify( const telem_ups::sampleT         &sample /**< [in] current usable sample */,
                 const std::set<std::string_view> &tokens /**< [in] current NUT status tokens */ );

    /// Log static identity once and track the cumulative transfer count.
    void diagnostics( const upsMonitorDetail::variablesT &variables /**< [in] current usable variables */ );

    /// Update the readable power-event property once for the confirmed transition.
    void powerEvent( const std::string &event /**< [in] confirmed power event token */ );

    /// Replace and publish the latest sample and record significant changes immediately.
    void updateSample( telem_ups::sampleT sample /**< [in] current completed poll */ );

    /// Publish the current sample and invalidate fields missing from it.
    void publishSample( const telem_ups::sampleT &sample /**< [in] current completed poll */ );

    /// Check whether periodic UPS telemetry is due.
    int checkRecordTimes();

    /// Write the latest sample when requested by the telemetry scheduler.
    int recordTelem( const telem_ups * /**< [in] telemetry type selector */ );
};

inline upsMonitor::upsMonitor() : MagAOXApp<true>( MAGAOX_CURRENT_SHA1, MAGAOX_REPO_MODIFIED )
{
}

inline void upsMonitor::setupConfig()
{
    config.add( "ups.target",
                "",
                "ups.target",
                argType::Required,
                "ups",
                "target",
                true,
                "string",
                "NUT target in the form name[@host[:port]]." );
    config.add( "ups.upsc",
                "",
                "ups.upsc",
                argType::Required,
                "ups",
                "upsc",
                false,
                "string",
                "Absolute path to upsc (default /usr/bin/upsc)." );
    config.add( "ups.interval",
                "",
                "ups.interval",
                argType::Required,
                "ups",
                "interval",
                false,
                "float",
                "Seconds between polls (default 2)." );
    config.add( "ups.timeout",
                "",
                "ups.timeout",
                argType::Required,
                "ups",
                "timeout",
                false,
                "float",
                "Seconds allowed for one upsc query (default 1)." );

    TELEMETER_SETUP_CONFIG( config );
}

inline void upsMonitor::loadConfig()
{
    if( loadConfigImpl( config ) < 0 )
    {
        m_shutdown = true;
    }
}

inline int upsMonitor::loadConfigImpl( appConfigurator &cfg )
{
    cfg( m_target, "ups.target" );
    cfg( m_upsc, "ups.upsc" );
    cfg( m_interval, "ups.interval" );
    cfg( m_timeout, "ups.timeout" );

    const auto at = m_target.find( '@' );

    if( m_target.empty() || m_target.front() == '-' || m_target.find_first_of( " \t\r\n\f\v" ) != m_target.npos ||
        at == 0 ||
        ( at != m_target.npos && ( at + 1 == m_target.size() || m_target.find( '@', at + 1 ) != m_target.npos ) ) )
    {
        return log<text_log, -1>( "ups.target must be a NUT target in the form name[@host[:port]].",
                                  logPrio::LOG_CRITICAL );
    }

    if( m_upsc.size() < 2 || m_upsc.front() != '/' )
    {
        return log<text_log, -1>( "ups.upsc must be an absolute executable path.", logPrio::LOG_CRITICAL );
    }

    if( !mx::math::isFinite( m_interval ) || m_interval <= 0 || !mx::math::isFinite( m_timeout ) || m_timeout <= 0 )
    {
        return log<text_log, -1>( "ups.interval and ups.timeout must be finite and positive.", logPrio::LOG_CRITICAL );
    }

    TELEMETER_LOAD_CONFIG( cfg );
    return 0;
}

inline int upsMonitor::registerIndiProperties()
{
    createROIndiText( m_indiP_powerEvent, "power_event", "event", "UPS Power Event", "UPS", "Event" );
    m_indiP_powerEvent["event"].setValue( "none" );

    createROIndiText( m_indiP_upsStatus, "ups_status", statusElements.front(), "UPS Status", "UPS" );

    for( size_t i = 1; i < statusElements.size(); ++i )
    {
        indi::addTextElement( m_indiP_upsStatus, statusElements[i] );
    }

    if( registerIndiPropertyReadOnly( m_indiP_powerEvent ) < 0 ||
        registerIndiPropertyReadOnly( m_indiP_upsStatus ) < 0 )
    {
        return -1;
    }

    for( size_t i = 0; i < telem_ups::metrics.size(); ++i )
    {
        const auto       &metric = telem_ups::metrics[i];
        auto             &prop   = m_indiP_measurements[i];
        const std::string label  = std::string( metric.m_key ) + " [" + std::string( metric.m_unit ) + "]";
        createROIndiNumber( prop, std::string( metric.m_member ), label, "UPS" );
        indi::addNumberElement(
            prop, "current", std::min( metric.m_min, unavailableMeasurement ), metric.m_max, 0.0, "%g" );
        prop["current"].set( unavailableMeasurement );

        if( registerIndiPropertyReadOnly( prop ) < 0 )
        {
            return -1;
        }
    }

    return 0;
}

inline int upsMonitor::appStartup()
{
    if( registerIndiProperties() < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, "Could not register the UPS INDI properties." } );
    }

    TELEMETER_APP_STARTUP;
    state( stateCodes::NOTCONNECTED );
    return 0;
}

inline int upsMonitor::appLogic()
{
    poll( clockT::now() );
    TELEMETER_APP_LOGIC;
    return 0;
}

inline int upsMonitor::appShutdown()
{
    m_command.shutdown();
    TELEMETER_APP_SHUTDOWN;
    return 0;
}

inline void upsMonitor::poll( clockT::time_point now )
{
    if( m_lastPoll && std::chrono::duration<double>( now - *m_lastPoll ).count() < m_interval )
    {
        return;
    }

    m_lastPoll        = now;
    const auto result = m_command.run( { m_upsc, m_target }, m_timeout );
    accept( result, clockT::now() );
}

inline void upsMonitor::accept( const sys::boundedCommand::result &result, clockT::time_point now )
{
    using namespace upsMonitorDetail;

    if( auto error = commandError( result ); !error.empty() )
    {
        unavailable( std::move( error ) );
        return;
    }

    const auto variables = parseVariables( result.m_output );
    const auto tokens    = statusTokens( value( variables, "ups.status" ) );

    if( tokens.empty() )
    {
        unavailable( "missing or malformed ups.status" );
        return;
    }

    if( tokens.contains( "WAIT" ) )
    {
        if( !m_waitSince )
        {
            m_waitSince = now;
        }

        const bool grace = m_confirmedStatus.empty() && now - *m_waitSince < std::chrono::seconds( 10 );
        unavailable( "NUT driver is initializing (WAIT)", grace );
        return;
    }

    if( m_outageReported )
    {
        log<text_log>( "UPS " + m_target + " communication restored", logPrio::LOG_NOTICE );
        m_outageReported = false;
    }

    state( stateCodes::READY );
    auto current = sample( variables, tokens );
    diagnostics( variables );
    notify( current, tokens );
    m_confirmedStatus = current.m_status;
    m_confirmedAlarm  = current.m_alarm;
    updateSample( std::move( current ) );
}

inline void upsMonitor::unavailable( std::string reason, bool grace )
{
    state( stateCodes::NOTCONNECTED );

    if( !grace && !m_outageReported )
    {
        log<text_log>( "UPS " + m_target + " data unavailable: " + reason, logPrio::LOG_WARNING );
        m_outageReported = true;
    }

    telem_ups::sampleT failure;
    failure.m_error = std::move( reason );
    updateSample( std::move( failure ) );
}

inline void upsMonitor::notify( const telem_ups::sampleT &sample, const std::set<std::string_view> &tokens )
{
    const auto        previous = upsMonitorDetail::statusTokens( m_confirmedStatus );
    const std::string prefix   = "UPS " + m_target + ' ';

    if( tokens.contains( "OB" ) && !m_onBattery )
    {
        m_onBattery = true;
        log<text_log>( prefix + "is on battery", logPrio::LOG_WARNING );
        powerEvent( "on_battery" );
    }
    else if( m_onBattery && tokens.contains( "OL" ) && !tokens.contains( "OB" ) )
    {
        m_onBattery = false;
        log<text_log>( prefix + "AC power restored", logPrio::LOG_NOTICE );
        powerEvent( "ac_restored" );
    }

    /// Operator message and severity for a recognized NUT fault flag.
    struct condition
    {
        std::string_view flag;     ///< Token in ups.status.
        std::string_view message;  ///< Short operator-facing condition.
        logPrioT         priority; ///< Severity when the condition becomes active.
    };

    constexpr condition faults[]{
        { "CAL", "runtime calibration on battery", logPrio::LOG_WARNING },
        { "RB", "replace battery", logPrio::LOG_WARNING },
        { "HB", "high battery", logPrio::LOG_WARNING },
        { "BYPASS", "in bypass", logPrio::LOG_WARNING },
        { "LB", "low battery", logPrio::LOG_ALERT },
        { "OVER", "overload", logPrio::LOG_ALERT },
        { "OFF", "output off", logPrio::LOG_ALERT },
        { "FSD", "forced shutdown reported", logPrio::LOG_ALERT },
        { "ALARM", "alarm", logPrio::LOG_ALERT },
    };

    for( const auto &[flag, message, priority] : faults )
    {
        const bool alarm     = flag == "ALARM";
        const bool active    = tokens.contains( flag ) || ( alarm && !sample.m_alarm.empty() );
        const bool wasActive = previous.contains( flag ) || ( alarm && !m_confirmedAlarm.empty() );

        if( active && ( !wasActive || ( alarm && sample.m_alarm != m_confirmedAlarm ) ) )
        {
            std::string text = prefix + std::string( message );

            if( alarm && !sample.m_alarm.empty() )
            {
                text += ": " + sample.m_alarm;
            }

            log<text_log>( text, priority );
        }
        else if( wasActive && !active )
        {
            log<text_log>( prefix + std::string( message ) + " cleared", logPrio::LOG_NOTICE );
        }
    }
}

inline void upsMonitor::diagnostics( const upsMonitorDetail::variablesT &variables )
{
    using upsMonitorDetail::value;
    const std::string prefix = "UPS " + m_target;

    if( m_confirmedStatus.empty() )
    {
        /// An allowed startup field and its legacy NUT name, when applicable.
        struct identityField
        {
            std::string_view key;        ///< Preferred NUT name.
            std::string_view fallback{}; ///< Equivalent NUT name on older or less capable drivers.
        };

        constexpr identityField fields[]{
            { "device.mfr", "ups.mfr" },
            { "device.model", "ups.model" },
            { "device.serial", "ups.serial" },
            { "device.part" },
            { "ups.mfr.date" },
            { "ups.vendorid" },
            { "ups.productid" },
            { "ups.firmware" },
            { "ups.firmware.aux" },
            { "driver.name" },
            { "driver.version" },
            { "driver.version.internal" },
            { "battery.date" },
            { "battery.date.maintenance" },
            { "battery.charge.low" },
            { "battery.lowruntimewarning" },
            { "battery.runtime.low" },
            { "input.transfer.low" },
            { "input.transfer.high" },
            { "input.sensitivity" },
            { "ups.test.interval" },
            { "ups.power.nominal" },
            { "ups.realpower.nominal" },
        };

        std::string identity = prefix + " configuration";

        for( const auto &[key, fallback] : fields )
        {
            auto val = value( variables, key );

            if( val.empty() && !fallback.empty() )
            {
                val = value( variables, fallback );
            }

            if( !val.empty() )
            {
                identity += ' ';
                identity += key;
                identity += '=';
                identity += val;
            }
        }

        log<text_log>( identity, logPrio::LOG_NOTICE );
    }

    if( const auto count =
            upsMonitorDetail::transferCount( value( variables, "experimental.statistics.battery.transfers" ) ) )
    {
        if( m_transfers && *m_transfers != *count )
        {
            log<text_log>( prefix + " battery transfers changed from " + std::to_string( *m_transfers ) + " to " +
                               std::to_string( *count ),
                           logPrio::LOG_NOTICE );
        }

        m_transfers = count;
    }
}

inline void upsMonitor::powerEvent( const std::string &event )
{
    std::lock_guard<std::mutex> lock( m_indiMutex );
    updateIfChanged( m_indiP_powerEvent, "event", event, INDI_OK );
}

inline void upsMonitor::updateSample( telem_ups::sampleT sample )
{
    const bool record = !m_sample || sample.changed( *m_sample );
    m_sample          = std::move( sample );
    publishSample( *m_sample );

    if( record )
    {
        recordTelem( static_cast<const telem_ups *>( nullptr ) );
    }
}

inline void upsMonitor::publishSample( const telem_ups::sampleT &sample )
{
    const bool                     available = sample.m_error.empty();
    const std::vector<std::string> statusValues{ sample.m_status,
                                                 sample.m_alarm,
                                                 sample.m_inputQuality,
                                                 sample.m_batteryLifetimeStatus,
                                                 sample.m_selfTestResult,
                                                 sample.m_error };

    std::lock_guard<std::mutex> lock( m_indiMutex );
    updateIfChanged( m_indiP_upsStatus, statusElements, statusValues, available ? INDI_OK : INDI_ALERT );

    for( size_t i = 0; i < sample.m_values.size(); ++i )
    {
        const auto &reading = sample.m_values[i];
        const auto  state   = reading ? INDI_OK : ( available ? INDI_IDLE : INDI_ALERT );
        updateIfChanged( m_indiP_measurements[i], "current", reading.value_or( unavailableMeasurement ), state );
    }
}

inline int upsMonitor::checkRecordTimes()
{
    if( !m_sample )
    {
        return 0;
    }

    return telemeterT::checkRecordTimes( telem_ups() );
}

inline int upsMonitor::recordTelem( const telem_ups * )
{
    return telem<telem_ups>( telem_ups::messageT( *m_sample ) );
}

} // namespace app
} // namespace MagAOX

#endif // app_upsMonitor_hpp
