/** \file trippLitePDU.hpp
 * \brief The MagAO-X Tripp Lite Power Distribution Unit controller.
 *
 * \ingroup trippLitePDU_files
 */

#ifndef trippLitePDU_hpp
#define trippLitePDU_hpp

#include <chrono>
#include <format>
#include <string_view>

#include "../../libMagAOX/libMagAOX.hpp" //Note this is included on command line to trigger pch
#include "../../magaox_git_version.h"

#ifdef XWC_SIM_MODE

    #include "trippLitePDU_simulator.hpp"

#endif

/** \defgroup trippLitePDU Tripp Lite PDU
 * \brief Control of MagAO-X Tripp Lite PDUs.
 *
 * <a href="../handbook/operating/software/apps/trippLitePDU.html">Application Documentation</a>
 *
 * \ingroup apps
 *
 */

/** \defgroup trippLitePDU_files Tripp Lite PDU Files
 * \ingroup trippLitePDU
 */

namespace MagAOX
{
namespace app
{

/// MagAO-X application to control a Tripp Lite power distribution unit (PDU).
/** The device outlets are organized into channels.  See \ref dev::outletController for details of configuring the
 * channels.
 *
 * The app monitors line frequency, input voltage, and output current. It evaluates electrical thresholds
 * only after parsing a complete sample from the current status reply.
 *
 * By default the app waits five seconds after each login before CLI setup and status polling.
 * Set `device.postLoginWait` in seconds to override the delay.
 *
 * \todo need username and secure password handling
 * \todo need to recognize signals in tty polls and not return errors, etc.
 * \todo research load warnings
 * \todo segfaults if device can not be reached on network -- make this an issue
 *
 * \ingroup trippLitePDU
 */
class trippLitePDU : public MagAOXApp<>,
                     public dev::outletController<trippLitePDU>,
                     public dev::telemeter<trippLitePDU>,
                     public dev::ioDevice
{

  protected:
    /** \name Configurable Parameters - Data
     * @{ */

    std::string m_deviceAddr;         ///< The device address
    std::string m_devicePort;         ///< The device port
    std::string m_deviceUsername;     ///< The login username for this device
    std::string m_devicePassFile;     ///< Password-file path relative to the secrets directory
    int         m_deviceVersion{ 0 }; ///< Version 0 = the old PDUs, version 1 = new PDUMH15NET2LX, which is a new login
                                      ///< procedure to get to the CLI.

    /// Seconds to wait after each successful login before issuing commands.
    int m_postLoginWait{ 5 };

    float m_freqLowWarn{ 59 };  ///< The low-frequency warning threshold
    float m_freqHighWarn{ 61 }; ///< The high-frequency warning threshold

    float m_freqLowAlert{ 58 };  ///< The low-frequency alert threshold
    float m_freqHighAlert{ 62 }; ///< The high-frequency alert threshold

    float m_freqLowEmerg{ 57 };  ///< The low-frequency emergency threshold
    float m_freqHighEmerg{ 63 }; ///< The high-frequency emergency threshold

    float m_voltLowWarn{ 105 };  ///< The low-voltage warning threshold
    float m_voltHighWarn{ 125 }; ///< The high-voltage warning threshold

    float m_voltLowAlert{ 101 };  ///< The low-voltage alert threshold
    float m_voltHighAlert{ 126 }; ///< The high-voltage alert threshold

    float m_voltLowEmerg{ 99 };   ///< The low-voltage emergency threshold
    float m_voltHighEmerg{ 128 }; ///< The high-voltage emergency threshold

    float m_currWarn{ 15 };  ///< The high-current warning threshold
    float m_currAlert{ 16 }; ///< The high-current alert threshold
    float m_currEmerg{ 20 }; ///< The high-current emergency threshold

    ///@}

#ifndef XWC_SIM_MODE
    tty::telnetConn m_telnetConn; ///< The telnet connection manager
#endif

    /// Earliest time to finish setup for the current login.
    std::chrono::steady_clock::time_point m_postLoginDeadline{};

    std::string m_status;         ///< The device status
    float       m_frequency{ 0 }; ///< The line frequency reported by the device.
    float       m_voltage{ 0 };   ///< The line voltage reported by the device.
    float       m_current{ 0 };   ///< The current being reported by the device.

    /// Last complete electrical measurement, ordered frequency/voltage/current.
    std::vector<float> m_pduSample{ 0, 0, 0 };

    /// Whether the most recent status acquisition supplied a complete electrical sample.
    bool m_pduValid{ false };

    /// Last failed connection result, cleared by a successful connection.
    int m_lastConnectError{ 0 };

    /// System error associated with the last failed connection.
    int m_lastConnectErrno{ 0 };

    /// Last parser result, cleared on disconnect or successful parsing.
    int m_lastParseError{ 0 };

    /// Last recorded electrical sample for per-instance change suppression.
    std::vector<float> m_lastPDUSample;

    /// Validity included in the most recent electrical telemetry record.
    bool m_lastPDUValid{ false };

    /// Whether an initial electrical telemetry snapshot has been recorded.
    bool m_pduTelemRecorded{ false };

    /// Allow the telemetry helper to dispatch this application's records.
    friend class dev::telemeter<trippLitePDU>;

    /// The single telemetry helper owned by this application.
    typedef dev::telemeter<trippLitePDU> telemeterT;

  public:
    /// Set the outlet numbering, command delay, and polling defaults.
    trippLitePDU();

    /// Destroy the PDU controller.
    ~trippLitePDU() noexcept
    {
    }

    /** \name MagAOXApp Interface
     *
     * @{
     */

    /// Register the device, electrical limits, outlet, and telemetry configuration.
    virtual void setupConfig();

    /// Load configuration and request shutdown if it is invalid.
    virtual void loadConfig();

    /// Load app and helper configuration, propagating invalid configuration.
    int loadConfigImpl( mx::app::appConfigurator &config /**< [in] app configuration */ );

    /// Check periodic deadlines for each telemetry type recorded by this app.
    int checkRecordTimes();

    /// Force an electrical snapshot for the telemetry scheduler.
    int recordTelem( const telem_pdu *type /**< [in] unused type selector */ );

    /// Record a complete electrical snapshot or invalidation when changed or forced.
    int recordPDU( bool force /**< [in] force a record even if unchanged */ = false );

    /// Force an observed outlet-state snapshot for the telemetry scheduler.
    int recordTelem( const telem_outlet *type /**< [in] unused type selector */ );

    /// Register INDI properties and start telemetry before the first connection attempt.
    virtual int appStartup();

    /// Connect, log in, and poll the PDU as its state permits.
    virtual int appLogic();

    /// Shut down application telemetry.
    virtual int appShutdown();

    ///@}

    /** \name outletController Interface
     *
     * @{
     */

    /// Update a single outlet state
    /** For the trippLitePDU this isn't possible for a single outlet, so this calls updateOutletStates.
     *
     * \returns 0 on success
     * \returns -1 on error
     */
    virtual int updateOutletState( int outletNum /**< [in] the outlet number to update */ );

    /// Poll the outlet states and electrical measurements.
    /** Sends `devstatus`, parses the result, and sets \ref m_pduValid for a complete electrical sample.
     *
     * \returns 0 if polling can continue, including after a recoverable status failure.
     * \returns -1 if recording the failure to telemetry fails.
     */
    virtual int updateOutletStates();

    /// Turn on an outlet.
    /**
     * \returns 0 on success
     * \returns -1 on error
     */
    virtual int turnOutletOn( int outletNum /**< [in] the outlet number to turn on */ );

    /// Turn off an outlet.
    /**
     * \returns 0 on success
     * \returns -1 on error
     */
    virtual int turnOutletOff( int outletNum /**< [in] the outlet number to turn off */ );

    ///@}

    /** \name Device Interface
     *
     * These functions invoke the simulator code when enabled.
     *
     * @{
     */
    /// Connect to the configured PDU or its simulator.
    int devConnect();

    /// Log in using the selected PowerAlert prompt protocol.
    int devLogin();

    /// Enter the CLI and wait for its prompt when the selected PowerAlert version requires it.
    /** \returns 0 on success or the transport error code on failure. */
    int devPostLogin();

    /// Get a status response, returning one for a deferred successful re-read.
    int devStatus( std::string &strRead /**< [out] raw device status response */ );

    /// Parse the PDU devstatus response.
    /** A complete electrical sample requires input voltage, input frequency, and output current in the same reply.
     *
     * \returns 0 if parsing succeeds, including replies with missing measurements.
     * \returns \<0 on error, with value indicating location of error.
     */
    int parsePDUStatus( std::string      &strRead /**< [in] raw response to parse */,
                        std::string_view *line /**< [out] optional view of the last line examined in strRead */
                        = nullptr );

    ///@}

    /// Log electrical threshold violations from the current complete sample.
    void updateAlarmsAndWarnings();

  protected:
    pcf::IndiProperty m_indiP_status; ///< Publishes the device's status string.
    pcf::IndiProperty m_indiP_load;   ///< Publishes the measured frequency, voltage, and current.

#ifdef XWC_SIM_MODE

  public:
    /// Simulator used only in builds explicitly selecting XWC_SIM_MODE.
    trippLitePDU_simulator m_simulator;

#endif
};

trippLitePDU::trippLitePDU() : MagAOXApp( MAGAOX_CURRENT_SHA1, MAGAOX_REPO_MODIFIED )
{
    m_firstOne   = true;
    m_stateDelay = 5;

    setNumberOfOutlets( 8 );
    m_loopPause = 2000000000; // Default to 2 sec loop pause to lessen the load on the PDUs.
}

void trippLitePDU::setupConfig()
{
    config.add( "device.address",
                "a",
                "device.address",
                argType::Required,
                "device",
                "address",
                false,
                "string",
                "The device address." );
    config.add(
        "device.port", "p", "device.port", argType::Required, "device", "port", false, "string", "The device port." );
    config.add( "device.username",
                "u",
                "device.username",
                argType::Required,
                "device",
                "username",
                false,
                "string",
                "The device login username." );
    config.add( "device.passfile",
                "",
                "device.passfile",
                argType::Required,
                "device",
                "passfile",
                false,
                "string",
                "The device login password file (relative to secrets dir)." );
    config.add( "device.powerAlertVersion",
                "",
                "device.powerAlertVersion",
                argType::Required,
                "device",
                "powerAlertVersion",
                false,
                "int",
                "The device network interface version.  0 is PDU..., 1 is newer LX platform." );
    config.add( "device.postLoginWait",
                "",
                "device.postLoginWait",
                argType::Required,
                "device",
                "postLoginWait",
                false,
                "int",
                "Seconds to wait after each successful login before CLI setup and polling. Default is 5." );

    dev::ioDevice::setupConfig( config );

    config.add( "limits.freqLowWarn",
                "",
                "limits.freqLowWarn",
                argType::Required,
                "limits",
                "freqLowWarn",
                false,
                "int",
                "The low-frequency warning threshold" );
    config.add( "limits.freqHighWarn",
                "",
                "limits.freqHighWarn",
                argType::Required,
                "limits",
                "freqHighWarn",
                false,
                "int",
                "The high-frequency warning threshold" );
    config.add( "limits.freqLowAlert",
                "",
                "limits.freqLowAlert",
                argType::Required,
                "limits",
                "freqLowAlert",
                false,
                "int",
                "The low-frequency alert threshold" );
    config.add( "limits.freqHighAlert",
                "",
                "limits.freqHighAlert",
                argType::Required,
                "limits",
                "freqHighAlert",
                false,
                "int",
                "The high-frequency alert threshold" );
    config.add( "limits.freqLowEmerg",
                "",
                "limits.freqLowEmerg",
                argType::Required,
                "limits",
                "freqLowEmerg",
                false,
                "int",
                "The low-frequency emergency threshold" );
    config.add( "limits.freqHighEmerg",
                "",
                "limits.freqHighEmerg",
                argType::Required,
                "limits",
                "freqHighEmerg",
                false,
                "int",
                "The high-frequency emergency threshold" );

    config.add( "limits.voltLowWarn",
                "",
                "limits.voltLowWarn",
                argType::Required,
                "limits",
                "voltLowWarn",
                false,
                "int",
                "The low-voltage warning threshold" );
    config.add( "limits.voltHighWarn",
                "",
                "limits.voltHighWarn",
                argType::Required,
                "limits",
                "voltHighWarn",
                false,
                "int",
                "The high-voltage warning threshold" );
    config.add( "limits.voltLowAlert",
                "",
                "limits.voltLowAlert",
                argType::Required,
                "limits",
                "voltLowAlert",
                false,
                "int",
                "The low-voltage alert threshold" );
    config.add( "limits.voltHighAlert",
                "",
                "limits.voltHighAlert",
                argType::Required,
                "limits",
                "voltHighAlert",
                false,
                "int",
                "The high-voltage alert threshold" );
    config.add( "limits.voltLowEmerg",
                "",
                "limits.voltLowEmerg",
                argType::Required,
                "limits",
                "voltLowEmerg",
                false,
                "int",
                "The low-voltage emergency threshold" );
    config.add( "limits.voltHighEmerg",
                "",
                "limits.voltHighEmerg",
                argType::Required,
                "limits",
                "voltHighEmerg",
                false,
                "int",
                "The high-voltage emergency threshold" );

    config.add( "limits.currWarn",
                "",
                "limits.currWarn",
                argType::Required,
                "limits",
                "currWarn",
                false,
                "int",
                "The high-current warning threshold" );
    config.add( "limits.currAlert",
                "",
                "limits.currAlert",
                argType::Required,
                "limits",
                "currAlert",
                false,
                "int",
                "The high-current alert threshold" );
    config.add( "limits.currEmerg",
                "",
                "limits.currEmerg",
                argType::Required,
                "limits",
                "currEmerg",
                false,
                "int",
                "The high-current emergency threshold" );

    dev::outletController<trippLitePDU>::setupConfig( config );
    TELEMETER_SETUP_CONFIG( config );
}

void trippLitePDU::loadConfig()
{
    if( loadConfigImpl( config ) < 0 )
    {
        log<text_log>( "Invalid outlet-controller configuration", logPrio::LOG_CRITICAL );
        m_shutdown = true;
    }
}

inline int trippLitePDU::loadConfigImpl( mx::app::appConfigurator &config )
{
    config( m_deviceAddr, "device.address" );
    config( m_devicePort, "device.port" );
    config( m_deviceUsername, "device.username" );
    config( m_devicePassFile, "device.passfile" );
    config( m_deviceVersion, "device.powerAlertVersion" );
    config( m_postLoginWait, "device.postLoginWait" );

    if( m_postLoginWait < 0 )
    {
        return log<text_log, -1>( "device.postLoginWait must be nonnegative", logPrio::LOG_ERROR );
    }

    if( dev::ioDevice::loadConfig( config ) < 0 )
    {
        return -1;
    }

    config( m_freqLowWarn, "limits.freqLowWarn" );
    config( m_freqHighWarn, "limits.freqHighWarn" );
    config( m_freqLowAlert, "limits.freqLowAlert" );
    config( m_freqHighAlert, "limits.freqHighAlert" );
    config( m_freqLowEmerg, "limits.freqLowEmerg" );
    config( m_freqHighEmerg, "limits.freqHighEmerg" );

    config( m_voltLowWarn, "limits.voltLowWarn" );
    config( m_voltHighWarn, "limits.voltHighWarn" );
    config( m_voltLowAlert, "limits.voltLowAlert" );
    config( m_voltHighAlert, "limits.voltHighAlert" );
    config( m_voltLowEmerg, "limits.voltLowEmerg" );
    config( m_voltHighEmerg, "limits.voltHighEmerg" );

    config( m_currWarn, "limits.currWarn" );
    config( m_currAlert, "limits.currAlert" );
    config( m_currEmerg, "limits.currEmerg" );

    if( dev::outletController<trippLitePDU>::loadConfig( config ) < 0 )
    {
        return -1;
    }
    TELEMETER_LOAD_CONFIG( config );
    return 0;
}

int trippLitePDU::appStartup()
{
#ifdef XWC_SIM_MODE
    log<text_log>( "XWC_SIM_MODE active" );
#endif

    // Register device status and electrical measurements.
    REG_INDI_NEWPROP_NOCB( m_indiP_status, "status", pcf::IndiProperty::Text );
    m_indiP_status.add( pcf::IndiElement( "value" ) );

    REG_INDI_NEWPROP_NOCB( m_indiP_load, "load", pcf::IndiProperty::Number );
    m_indiP_load.add( pcf::IndiElement( "frequency" ) );
    m_indiP_load.add( pcf::IndiElement( "voltage" ) );
    m_indiP_load.add( pcf::IndiElement( "current" ) );

    if( dev::outletController<trippLitePDU>::appStartup() < 0 )
    {
        return log<text_log, -1>( "Error setting up INDI for outlet control.", logPrio::LOG_CRITICAL );
    }

    TELEMETER_APP_STARTUP;
    state( stateCodes::NOTCONNECTED );

    return 0;
}

int trippLitePDU::appLogic()
{
    TELEMETER_APP_LOGIC;

    if( state() == stateCodes::NOTCONNECTED )
    {
        int rv = devConnect();

        if( rv < 0 )
        {
            int connectErrno = ( rv == TELNET_E_SOCKET || rv == TELNET_E_BIND || rv == TELNET_E_CONNECT ) ? errno : 0;

            if( rv != m_lastConnectError || connectErrno != m_lastConnectErrno )
            {
                log<software_error>( { connectErrno,
                                       rv,
                                       "Failed to connect to " + m_deviceAddr + ":" + m_devicePort + ": " +
                                           tty::ttyErrorString( rv ) } );
                m_lastConnectError = rv;
                m_lastConnectErrno = connectErrno;
            }

            return 0;
        }

        m_lastConnectError = 0;
        state( stateCodes::CONNECTED );

        if( !stateLogged() )
        {
            log<text_log>( "Connected to " + m_deviceAddr + ":" + m_devicePort );
        }
    }

    if( state() == stateCodes::CONNECTED )
    {
        int rv = devLogin();

        if( rv == 0 )
        {
            m_postLoginDeadline = std::chrono::steady_clock::now() + std::chrono::seconds( m_postLoginWait );
            state( stateCodes::LOGGEDIN );
        }
        else
        {
            if( rv == TELNET_E_LOGINTIMEOUT )
            {
                state( stateCodes::NOTCONNECTED );
                log<text_log>( "login timedout", logPrio::LOG_ERROR );
                return 0;
            }

            state( stateCodes::FAILURE );
            log<text_log>( "login failure", logPrio::LOG_CRITICAL );
            return -1;
        }
    }

    if( state() == stateCodes::LOGGEDIN )
    {
        if( std::chrono::steady_clock::now() < m_postLoginDeadline )
        {
            return 0;
        }

        int rv = devPostLogin();

        if( rv < 0 )
        {
            log<software_error>( { 0, rv, "Could not enter the PowerAlert CLI: " + tty::ttyErrorString( rv ) } );
            state( stateCodes::NOTCONNECTED );
            return 0;
        }

        state( stateCodes::READY );
    }

    if( state() == stateCodes::READY )
    {
        std::unique_lock<std::mutex> lock( m_indiMutex, std::try_to_lock );

        if( !lock.owns_lock() )
        {
            return 0;
        }

        int rv = updateOutletStates();

        if( rv < 0 )
        {
            return log<software_error, -1>();
        }

        if( m_pduValid )
        {
            updateAlarmsAndWarnings();
        }

        if( recordOutletStates() < 0 || recordPDU() < 0 )
        {
            return -1;
        }

        return 0;
    }

    state( stateCodes::FAILURE );
    log<text_log>( "appLogic fell through", logPrio::LOG_CRITICAL );
    return -1;
}

int trippLitePDU::appShutdown()
{
    TELEMETER_APP_SHUTDOWN;
    return 0;
}

int trippLitePDU::updateOutletState( int outletNum )
{
    static_cast<void>( outletNum );

    return updateOutletStates(); // We can't do just one.
}

int trippLitePDU::updateOutletStates()
{
    std::string strRead;
    int         rv = devStatus( strRead );

    if( rv < 0 )
    {
        state( stateCodes::NOTCONNECTED );
        m_pduValid       = false;
        m_lastParseError = 0;
        setAllOutletStates( OUTLET_STATE_UNKNOWN );

        if( recordOutletStates() < 0 )
        {
            return -1;
        }

        return recordPDU();
    }

    if( rv > 0 )
    {
        m_pduValid = false;
        return recordPDU(); // The deferred response is not a new parsed measurement.
    }

    std::string_view lastLine;
    rv = parsePDUStatus( strRead, &lastLine );

    if( rv == 0 )
    {
        updateIfChanged( m_indiP_status, "value", m_status );

        updateIfChanged( m_indiP_load, "frequency", m_frequency );

        updateIfChanged( m_indiP_load, "voltage", m_voltage );

        updateIfChanged( m_indiP_load, "current", m_current );

        dev::outletController<trippLitePDU>::updateINDI();
    }
    else if( rv != m_lastParseError )
    {
        constexpr size_t maxLoggedLine = 120;
        std::string      message       = "devstatus parse error, rejected line: ";

        for( unsigned char byte : lastLine.substr( 0, maxLoggedLine ) )
        {
            if( byte >= ' ' && byte <= '~' )
            {
                message += static_cast<char>( byte );
            }
            else
            {
                message += std::format( "\\x{:02x}", byte );
            }
        }

        if( lastLine.size() > maxLoggedLine )
        {
            message += "...";
        }

        log<software_error>( { 0, rv, message } );
    }

    m_lastParseError = rv;
    return 0;
}

int trippLitePDU::turnOutletOn( int outletNum )
{
    std::lock_guard<std::mutex> guard( m_indiMutex ); // Lock the mutex before doing anything

#ifndef XWC_SIM_MODE
    std::string cmd =
        std::format( "loadctl on -o {} --force\r", ( outletNum + 1 ) ); // Internally 0 counted, device starts at 1.

    int rv = m_telnetConn.writeRead( cmd, true, m_writeTimeout, m_readTimeout );

#else

    int rv = m_simulator.turnOutletOn( outletNum );

#endif

    if( rv < 0 )
    {
        return log<software_error, -1>( { 0, rv, "telnet error" } );
    }

    return 0;
}

int trippLitePDU::turnOutletOff( int outletNum )
{
    std::lock_guard<std::mutex> guard( m_indiMutex ); // Lock the mutex before doing anything

#ifndef XWC_SIM_MODE
    std::string cmd =
        std::format( "loadctl off -o {} --force\r", ( outletNum + 1 ) ); // Internally 0 counted, device starts at 1.

    int rv = m_telnetConn.writeRead( cmd, true, m_writeTimeout, m_readTimeout );

#else

    int rv = m_simulator.turnOutletOff( outletNum );

#endif

    if( rv < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, 0, rv, "telnet error" } );
    }

    return 0;
}

int trippLitePDU::devConnect()
{
#ifndef XWC_SIM_MODE

    return m_telnetConn.connect( m_deviceAddr, m_devicePort );

#else

    return m_simulator.connect( m_deviceAddr, m_devicePort );

#endif
}

int trippLitePDU::devLogin()
{
#ifndef XWC_SIM_MODE

    // Newer version of power alert changed login (at least the first one)
    if( m_deviceVersion > 0 )
    {
        m_telnetConn.m_usernamePrompt = "login:";
        m_telnetConn.m_prompt         = ">>";
    }

    return m_telnetConn.login( "localadmin", "localadmin" );

#else

    return m_simulator.login( "localadmin", "localadmin" );

#endif
}

int trippLitePDU::devPostLogin()
{

#ifndef XWC_SIM_MODE

    // For newer version of power alert we need to select C.L.I.
    if( m_deviceVersion > 0 )
    {
        m_telnetConn.m_prompt = "$> ";
        return m_telnetConn.writeRead( "E\n", false, m_writeTimeout, m_readTimeout );
    }

#else

    m_simulator.postLogin();

#endif

    return 0;
}

int trippLitePDU::devStatus( std::string &strRead )
{
#ifndef XWC_SIM_MODE

    int rv = m_telnetConn.writeRead( "devstatus\n", true, m_writeTimeout, m_readTimeout );

    strRead = m_telnetConn.m_strRead;

    if( rv == TTY_E_TIMEOUTONREAD || rv == TTY_E_TIMEOUTONREADPOLL )
    {
        rv = m_telnetConn.read( m_readTimeout, false );

        if( rv < 0 )
        {
            log<software_error>( { __FILE__,
                                   __LINE__,
                                   0,
                                   rv,
                                   "devstatus timeout, timed out on re-read: " + tty::ttyErrorString( rv ) } );
            return -1;
        }

        log<text_log>( "devstatus timeout, re-read successful" );

        return 1;
    }
    else if( rv < 0 )
    {
        log<software_error>( { __FILE__, __LINE__, 0, rv, tty::ttyErrorString( rv ) } );
        return -1;
    }

    return 0;

#else

    return m_simulator.devStatus( strRead );

#endif
}

int trippLitePDU::parsePDUStatus( std::string &strRead, std::string_view *line )
{
    m_pduValid         = false;
    bool   haveVoltage = false, haveFrequency = false, haveCurrent = false;
    size_t curpos = 0;

    if( line )
    {
        *line = {};
    }

    curpos = strRead.find_first_of( "\r\n", curpos );

    std::string sstr;

    while( curpos < strRead.size() )
    {
        size_t eol = strRead.find_first_of( "\r\n", curpos );

        if( eol == std::string::npos )
        {
            eol = strRead.size();
        }

        if( eol == curpos )
        {
            curpos = eol + 1;
            continue;
        }

        if( line )
        {
            *line = std::string_view( strRead ).substr( curpos, eol - curpos );
        }

        sstr   = strRead.substr( curpos, eol - curpos );
        curpos = eol + 1;

        if( sstr[0] == '-' || sstr[0] == '0' || sstr[0] == 'L' || sstr[0] == ' ' || sstr[0] == 'D' || sstr[0] == '$' )
        {
            continue;
        }

        if( sstr[0] == 'I' )
        {
            if( sstr.size() <= 6 )
            {
                return -14;
            }
            if( sstr[6] == 'V' )
            {
                size_t begin = sstr.find( ' ', 6 );
                if( begin == std::string::npos )
                {
                    return -1;
                }

                begin = sstr.find_first_not_of( ' ', begin );
                if( begin == std::string::npos )
                {
                    return -2;
                }

                size_t end = sstr.find( 'V', begin );
                if( end == std::string::npos )
                {
                    return -3;
                }

                std::istringstream value( sstr.substr( begin, end - begin ) );
                float              V;
                if( !( value >> V ) )
                {
                    return -16;
                }
                value >> std::ws;
                if( !value.eof() )
                {
                    return -16;
                }
                m_voltage   = V;
                haveVoltage = true;
            }

            else if( sstr[6] == 'F' )
            {
                size_t begin = sstr.find( ' ', 6 );
                if( begin == std::string::npos )
                {
                    return -4;
                }

                begin = sstr.find_first_not_of( ' ', begin );
                if( begin == std::string::npos )
                {
                    return -5;
                }

                size_t end = sstr.find( 'H', begin );
                if( end == std::string::npos )
                {
                    return -6;
                }

                std::istringstream value( sstr.substr( begin, end - begin ) );
                float              F;
                if( !( value >> F ) )
                {
                    return -17;
                }
                value >> std::ws;
                if( !value.eof() )
                {
                    return -17;
                }
                m_frequency   = F;
                haveFrequency = true;
            }
            else
            {
                return -1;
            }
        }
        else if( sstr[0] == 'O' )
        {
            if( sstr.size() <= 8 )
            {
                return -15;
            }
            if( sstr[7] == 'C' )
            {
                size_t begin = sstr.find( ' ', 7 );
                if( begin == std::string::npos )
                {
                    return -7;
                }

                begin = sstr.find_first_not_of( ' ', begin );
                if( begin == std::string::npos )
                {
                    return -8;
                }

                size_t end = sstr.find( 'A', begin );
                if( end == std::string::npos )
                {
                    return -9;
                }

                std::istringstream value( sstr.substr( begin, end - begin ) );
                float              C;
                if( !( value >> C ) )
                {
                    return -18;
                }
                value >> std::ws;
                if( !value.eof() )
                {
                    return -18;
                }
                m_current   = C;
                haveCurrent = true;
            }
            else if( sstr[8] == 'O' )
            {
                std::vector<int> outletStates( m_outletStates.size(), OUTLET_STATE_OFF );

                size_t begin = sstr.find( ' ', 8 );
                if( begin == std::string::npos )
                {
                    return -10;
                }

                begin = sstr.find_first_not_of( ' ', begin );

                if( begin == std::string::npos )
                {
                    return -11;
                }

                while( begin < sstr.size() )
                {
                    size_t end = sstr.find( ' ', begin );
                    if( end == std::string::npos )
                    {
                        end = sstr.size();
                    }

                    int onum = atoi( sstr.substr( begin, end - begin ).c_str() );

                    if( onum > 0 && onum < 9 )
                    {
                        outletStates[onum - 1] = OUTLET_STATE_ON; // this outlet is on.
                    }
                    begin = sstr.find_first_not_of( ' ', end + 1 );
                }

                for( size_t i = 0; i < m_outletStates.size(); ++i )
                {
                    setOutletState( i, outletStates[i] );
                }
            }
            else if( sstr[7] == 'V' || sstr[7] == 'F' )
            {
                continue;
            }
            else
            {
                return -12;
            }
        }
        else
        {
            return -13;
        }
    }

    if( haveVoltage && haveFrequency && haveCurrent )
    {
        m_pduSample = { m_frequency, m_voltage, m_current };
        m_pduValid  = true;
    }
    return 0;
}

void trippLitePDU::updateAlarmsAndWarnings()
{
    if( m_frequency <= m_freqLowEmerg )
    {
        log<text_log>( "Frequency is " + std::to_string( m_frequency ) + " Hz, below " +
                           std::to_string( m_freqLowEmerg ) + " Hz.",
                       logPrio::LOG_EMERGENCY );
    }
    else if( m_frequency >= m_freqHighEmerg )
    {
        log<text_log>( "Frequency is " + std::to_string( m_frequency ) + " Hz, above " +
                           std::to_string( m_freqHighEmerg ) + " Hz.",
                       logPrio::LOG_EMERGENCY );
    }
    else if( m_frequency <= m_freqLowAlert )
    {
        log<text_log>( "Frequency is " + std::to_string( m_frequency ) + " Hz, below " +
                           std::to_string( m_freqLowAlert ) + " Hz.",
                       logPrio::LOG_ALERT );
    }
    else if( m_frequency >= m_freqHighAlert )
    {
        log<text_log>( "Frequency is " + std::to_string( m_frequency ) + " Hz, above " +
                           std::to_string( m_freqHighAlert ) + " Hz.",
                       logPrio::LOG_ALERT );
    }
    else if( m_frequency <= m_freqLowWarn )
    {
        log<text_log>( "Frequency is " + std::to_string( m_frequency ) + " Hz, below " +
                           std::to_string( m_freqLowWarn ) + " Hz.",
                       logPrio::LOG_WARNING );
    }
    else if( m_frequency >= m_freqHighWarn )
    {
        log<text_log>( "Frequency is " + std::to_string( m_frequency ) + " Hz, above " +
                           std::to_string( m_freqHighWarn ) + " Hz.",
                       logPrio::LOG_WARNING );
    }

    if( m_voltage <= m_voltLowEmerg )
    {
        log<text_log>( "Voltage is " + std::to_string( m_voltage ) + " V, below " + std::to_string( m_voltLowEmerg ) +
                           " V.",
                       logPrio::LOG_EMERGENCY );
    }
    else if( m_voltage >= m_voltHighEmerg )
    {
        log<text_log>( "Voltage is " + std::to_string( m_voltage ) + " V, above " + std::to_string( m_voltHighEmerg ) +
                           " V.",
                       logPrio::LOG_EMERGENCY );
    }
    else if( m_voltage <= m_voltLowAlert )
    {
        log<text_log>( "Voltage is " + std::to_string( m_voltage ) + " V, below " + std::to_string( m_voltLowAlert ) +
                           " V.",
                       logPrio::LOG_ALERT );
    }
    else if( m_voltage >= m_voltHighAlert )
    {
        log<text_log>( "Voltage is " + std::to_string( m_voltage ) + " V, above " + std::to_string( m_voltHighAlert ) +
                           " V.",
                       logPrio::LOG_ALERT );
    }
    else if( m_voltage <= m_voltLowWarn )
    {
        log<text_log>( "Voltage is " + std::to_string( m_voltage ) + " V, below " + std::to_string( m_voltLowWarn ) +
                           " V.",
                       logPrio::LOG_WARNING );
    }
    else if( m_voltage >= m_voltHighWarn )
    {
        log<text_log>( "Voltage is " + std::to_string( m_voltage ) + " V, above " + std::to_string( m_voltHighWarn ) +
                           " V.",
                       logPrio::LOG_WARNING );
    }

    if( m_current >= m_currEmerg )
    {
        log<text_log>( "Current is " + std::to_string( m_current ) + " A, above " + std::to_string( m_currEmerg ) +
                           " A.",
                       logPrio::LOG_EMERGENCY );
    }
    else if( m_current >= m_currAlert )
    {
        log<text_log>( "Current is " + std::to_string( m_current ) + " A, above " + std::to_string( m_currAlert ) +
                           " A.",
                       logPrio::LOG_ALERT );
    }
    else if( m_current >= m_currWarn )
    {
        log<text_log>( "Current is " + std::to_string( m_current ) + " A, above " + std::to_string( m_currWarn ) +
                           " A.",
                       logPrio::LOG_WARNING );
    }
}

inline int trippLitePDU::recordTelem( const telem_pdu * )
{
    return recordPDU( true );
}

inline int trippLitePDU::recordPDU( bool force )
{
    if( !force && m_pduTelemRecorded && m_lastPDUValid == m_pduValid && m_lastPDUSample == m_pduSample )
    {
        return 0;
    }
    int rv = telem<telem_pdu>( { m_pduSample[0], m_pduSample[1], m_pduSample[2], m_pduValid } );
    if( rv < 0 )
    {
        return rv;
    }
    m_lastPDUSample    = m_pduSample;
    m_lastPDUValid     = m_pduValid;
    m_pduTelemRecorded = true;
    return 0;
}

inline int trippLitePDU::checkRecordTimes()
{
    return telemeterT::checkRecordTimes( telem_outlet(), telem_pdu() );
}

inline int trippLitePDU::recordTelem( const telem_outlet * )
{
    return recordOutletStates( true );
}

} // namespace app
} // namespace MagAOX

#endif // trippLitePDU_hpp
