/** \file upsMonitor_test.cpp
 * \brief Offline tests of UPS capture, transition reporting and telemetry.
 * \ingroup upsMonitor_unit_test
 */
#include "../../../tests/testXWC.hpp"
#include "../upsMonitor.hpp"
#include "../../../libMagAOX/logger/generated/logMemberAccessor.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>

namespace libXWCTest
{
namespace upsMonitorTest
{

using namespace MagAOX::app;
using namespace MagAOX::logger;
using namespace std::chrono_literals;
using MagAOX::sys::boundedCommand;

/// \cond UPSMONITOR_TEST_HARNESS

/// Capture live INDI XML into memory using only the test's own local FIFOs.
class localDriver : public indiDriver<MagAOXApp<true>>
{
  public:
    /// Open private FIFOs and enable responses without activating the driver.
    explicit localDriver( MagAOXApp<true> *parent /**< [in] owner of the test FIFOs */ );

    /// Release the input descriptor owned by an inactive driver.
    ~localDriver() override;

    /// Store one serialized property change or log message.
    void sendXml( const std::string &xml /**< [in] serialized INDI update */ ) const override;

    mutable std::vector<std::string> m_xml; ///< Captured INDI messages in publish order.

  private:
    int m_input{ -1 }; ///< Input descriptor of the unactivated driver.
};

localDriver::localDriver( MagAOXApp<true> *parent ) : indiDriver<MagAOXApp<true>>( parent, "ups-test", "0", "1.7" )
{
    enableResponseMode( true );
    struct stat input{};
    REQUIRE( stat( parent->driverInName().c_str(), &input ) == 0 );

    for( const auto &entry : std::filesystem::directory_iterator( "/proc/self/fd" ) )
    {
        const int   fd = std::stoi( entry.path().filename() );
        struct stat candidate{};

        if( fstat( fd, &candidate ) == 0 && candidate.st_dev == input.st_dev && candidate.st_ino == input.st_ino )
        {
            m_input = fd;
            break;
        }
    }

    REQUIRE( m_input >= 0 );
}

localDriver::~localDriver()
{
    close( m_input );
    setInputFd( -1 );
}

void localDriver::sendXml( const std::string &xml ) const
{
    m_xml.push_back( xml );
}

/// Run the production query and reporting methods with isolated logs and INDI serialization.
class monitorHarness : public upsMonitor
{
  public:
    using upsMonitor::accept;
    using upsMonitor::checkRecordTimes;
    using upsMonitor::clockT;
    using upsMonitor::handleGetProperties;
    using upsMonitor::loadConfigImpl;
    using upsMonitor::m_command;
    using upsMonitor::m_configName;
    using upsMonitor::m_interval;
    using upsMonitor::m_outageReported;
    using upsMonitor::m_sample;
    using upsMonitor::m_target;
    using upsMonitor::m_timeout;
    using upsMonitor::m_transfers;
    using upsMonitor::m_upsc;
    using upsMonitor::poll;

    /// Create private logs, telemetry and an inactive INDI driver.
    monitorHarness();

    /// Flush and remove the private test files.
    ~monitorHarness() noexcept override;

    /// Replace the fake client with a script for the next poll.
    void fakeClient( const std::string &body /**< [in] script following the shell interpreter line */ );

    /// Flush the queued records and deliver queued process logs to the INDI capture.
    void flush();

    /// Return the production XML captured so far.
    const std::vector<std::string> &messages() const;

    /// Read and validate records of the selected event type in file order.
    std::vector<flatlogs::bufferPtrT> records( bool telemetry /**< [in] whether to read telemetry or process logs */,
                                               flatlogs::eventCodeT code /**< [in] desired event type */ ) const;

    /// Load a private application configuration including telemetry settings.
    int loadSettings( const std::string &settings /**< [in] configuration under the ups section */ );

  private:
    std::filesystem::path m_root; ///< Temporary directory owned by this harness.
};

monitorHarness::monitorHarness()
{
    char path[] = "/tmp/ups-monitor-XXXXXX";
    REQUIRE( mkdtemp( path ) != nullptr );
    m_root       = path;
    m_configName = "ups-test";
    m_target     = "mock@localhost";
    m_log.logPath( m_root );
    m_log.logName( "process" );
    m_log.logExt( "binlog" );
    m_log.logLevel( logPrio::LOG_INFO );
    m_log.requestRotation();
    m_tel.logPath( m_root );
    m_tel.logName( "telemetry" );
    m_tel.logExt( "bintel" );
    m_tel.logLevel( logPrio::LOG_TELEM );
    m_driverInName   = ( m_root / "in" ).string();
    m_driverOutName  = ( m_root / "out" ).string();
    m_driverCtrlName = ( m_root / "ctrl" ).string();

    for( const auto &pathName : { m_driverInName, m_driverOutName, m_driverCtrlName } )
    {
        REQUIRE( mkfifo( pathName.c_str(), 0600 ) == 0 );
    }

    m_indiDriver = new localDriver( this );
    REQUIRE( m_indiDriver->good() );
    createROIndiText( m_indiP_state, "fsm", "state" );
    REQUIRE( registerIndiProperties() == 0 );
    REQUIRE( m_indiP_powerEvent.getPerm() == pcf::IndiProperty::ReadOnly );
    REQUIRE( m_indiP_powerEvent["event"].get() == "none" );
}

monitorHarness::~monitorHarness() noexcept
{
    flush();
    delete m_indiDriver;
    m_indiDriver = nullptr;
    std::error_code error;
    std::filesystem::remove_all( m_root, error );
}

void monitorHarness::fakeClient( const std::string &body )
{
    m_upsc = ( m_root / "upsc" ).string();
    std::ofstream script( m_upsc );
    script << "#!/bin/sh\n" << body << '\n';
    script.close();
    REQUIRE( script.good() );
    REQUIRE( chmod( m_upsc.c_str(), 0700 ) == 0 );
}

void monitorHarness::flush()
{
    m_tel.logShutdown( true );
    m_tel.logThreadExec();
    m_log.logShutdown( true );
    m_log.logThreadExec();
}

const std::vector<std::string> &monitorHarness::messages() const
{
    return static_cast<const localDriver *>( m_indiDriver )->m_xml;
}

std::vector<flatlogs::bufferPtrT> monitorHarness::records( bool telemetry, flatlogs::eventCodeT code ) const
{
    std::vector<flatlogs::bufferPtrT>  found;
    std::vector<std::filesystem::path> files;

    for( const auto &entry : std::filesystem::recursive_directory_iterator( m_root ) )
    {
        if( entry.path().extension() == MagAOX::logger::logExtensionForVersion( telemetry ? ".bintel" : ".binlog",
                                                                                 flatlogs::logVersionDefault ) )
        {
            files.push_back( entry.path() );
        }
    }

    std::sort( files.begin(), files.end() );

    for( const auto &file : files )
    {
        std::ifstream input( file, std::ios::binary );
        REQUIRE( input.good() );
        std::vector<char> bytes( ( std::istreambuf_iterator<char>( input ) ), {} );

        for( size_t offset = 0; offset < bytes.size(); )
        {
            char *entry = bytes.data() + offset;

            flatlogs::parsedEntry parsed =
                flatlogs::parseEntry( entry, bytes.size() - offset, flatlogs::logVersionDefault );
            REQUIRE( parsed.status == flatlogs::entryStatus::checksumOk );
            size_t size = parsed.entrySize;

            if( parsed.eventCode == code )
            {
                REQUIRE( logVerify( code, flatlogs::logHeader::messageBuffer( entry ), parsed.msgLen ) );
                flatlogs::bufferPtrT record( new char[size], std::default_delete<char[]>{} );
                std::copy_n( entry, size, record.get() );
                found.push_back( std::move( record ) );
            }

            offset += size;
        }
    }

    return found;
}

int monitorHarness::loadSettings( const std::string &settings )
{
    auto          path = m_root / "ups.conf";
    std::ofstream output( path );
    output << "[ups]\n" << settings << '\n';
    output.close();

    setupConfig();
    config.readConfig( path.string() );
    return loadConfigImpl( config );
}

/// Read the saved upsc transcript from the app directory.
std::string capture( const std::string &name /**< [in] capture filename */ )
{
    const auto    directory = std::filesystem::read_symlink( "/proc/self/exe" ).parent_path().parent_path() / "doc";
    std::ifstream file( directory / name );
    REQUIRE( file.good() );
    return { std::istreambuf_iterator<char>( file ), {} };
}

/// Count actual INDI messages or updates containing all the requested fragments.
size_t countMessages( const std::vector<std::string> &messages /**< [in] emitted INDI XML */,
                      std::string_view                first /**< [in] required substring */,
                      std::string_view                second = "" /**< [in] optional second substring */ )
{
    return std::count_if( messages.begin(),
                          messages.end(),
                          [&]( const auto &message )
                          {
                              return message.find( first ) != message.npos && message.find( second ) != message.npos;
                          } );
}

/// Decode the most recent matching INDI definition or update.
pcf::IndiProperty publishedProperty( const std::vector<std::string> &messages /**< [in] emitted INDI XML */,
                                     std::string_view                tag /**< [in] XML tag for the message type */,
                                     const std::string              &name /**< [in] INDI property name */ )
{
    const auto attribute = "name=\"" + name + '"';
    const auto match =
        std::find_if( messages.rbegin(),
                      messages.rend(),
                      [&]( const auto &message )
                      {
                          return message.find( tag ) != message.npos && message.find( attribute ) != message.npos;
                      } );
    REQUIRE( match != messages.rend() );

    pcf::IndiXmlParser parser;
    std::string        error;
    parser.parseXml( *match, error );
    REQUIRE( error.empty() );
    REQUIRE( parser.getState() == pcf::IndiXmlParser::CompleteState );
    return parser.createIndiMessage().getProperty();
}

/// \endcond

/// Expose every logged field, including a dedicated runtime property with explicit unavailable values.
TEST_CASE( "UPS samples publish all telemetry fields via read-only INDI", "[upsMonitor]" )
{
    // clang-format off
#ifdef UPSMONITOR_TEST_DOXYGEN_REF
    MagAOX::app::upsMonitor::registerIndiProperties();
    MagAOX::app::upsMonitor::publishSample();
#endif
    // clang-format on

    monitorHarness app;
    app.handleGetProperties( pcf::IndiProperty() );

    for( const auto &metric : telem_ups::metrics )
    {
        const auto prop = publishedProperty( app.messages(), "<defNumberVector", std::string( metric.m_member ) );
        CHECK( prop.getPerm() == pcf::IndiProperty::ReadOnly );
        CHECK( prop.getState() == INDI_IDLE );
        CHECK( prop["current"].get<double>() == -1 );
    }

    const auto def = publishedProperty( app.messages(), "<defTextVector", "ups_status" );
    CHECK( def.getPerm() == pcf::IndiProperty::ReadOnly );
    CHECK( def.getState() == INDI_IDLE );
    CHECK( def.getNumElements() == 6 );

    const auto now     = monitorHarness::clockT::now();
    const auto success = boundedCommand::status::success;
    app.accept( { success, capture( "rtc_upsc_smc1500.txt" ) + "ups.alarm: Test alarm\n", "", 0 }, now );

    for( size_t i = 0; i < telem_ups::metrics.size(); ++i )
    {
        const auto prop =
            publishedProperty( app.messages(), "<setNumberVector", std::string( telem_ups::metrics[i].m_member ) );
        CHECK( prop.getState() == INDI_OK );
        REQUIRE( app.m_sample->m_values[i] );
        CHECK( prop["current"].get<double>() == *app.m_sample->m_values[i] );
    }

    auto status = publishedProperty( app.messages(), "<setTextVector", "ups_status" );
    CHECK( status.getState() == INDI_OK );
    CHECK( status["status"].get() == "OL" );
    CHECK( status["alarm"].get() == "Test alarm" );
    CHECK( status["input_quality"].get() == "Acceptable" );
    CHECK( status["battery_lifetime_status"].get() == "LifeTimeStatusOK" );
    CHECK( status["self_test_result"].get() == "Passed Internal" );
    CHECK( status["error"].get().empty() );

    app.accept( { success, capture( "aoc_upsc_smc3000.txt" ), "", 0 }, now + 2s );
    auto runtime = publishedProperty( app.messages(), "<setNumberVector", "battery_runtime" );
    CHECK( runtime.getState() == INDI_IDLE );
    CHECK( runtime["current"].get<double>() == -1 );
    CHECK( publishedProperty( app.messages(), "<setNumberVector", "load" ).getState() == INDI_OK );

    app.accept( { success, "ups.status: OL\nups.temperature: -1\nbattery.runtime: 0\n", "", 0 }, now + 4s );
    runtime = publishedProperty( app.messages(), "<setNumberVector", "battery_runtime" );
    CHECK( runtime.getState() == INDI_OK );
    CHECK( runtime["current"].get<double>() == 0 );
    const auto temperature = publishedProperty( app.messages(), "<setNumberVector", "temperature" );
    CHECK( temperature.getState() == INDI_OK );
    CHECK( temperature["current"].get<double>() == -1 );

    const boundedCommand::result changing{
        success, "ups.status: OL\nups.temperature: -1\nbattery.runtime: 125\n", "", 0 };
    app.accept( changing, now + 6s );
    CHECK( publishedProperty( app.messages(), "<setNumberVector", "battery_runtime" )["current"].get<double>() == 125 );
    const auto updates = app.messages().size();
    app.accept( changing, now + 8s );
    CHECK( app.messages().size() == updates );

    app.accept( { boundedCommand::status::exitError, "", "Error: Data stale", 1 }, now + 10s );

    for( const auto &metric : telem_ups::metrics )
    {
        const auto prop = publishedProperty( app.messages(), "<setNumberVector", std::string( metric.m_member ) );
        CHECK( prop.getState() == INDI_ALERT );
        CHECK( prop["current"].get<double>() == -1 );
    }

    status = publishedProperty( app.messages(), "<setTextVector", "ups_status" );
    CHECK( status.getState() == INDI_ALERT );
    CHECK( status["status"].get().empty() );
    CHECK( status["input_quality"].get().empty() );
    CHECK( status["error"].get().find( "Data stale" ) != std::string::npos );

    app.accept( { success, capture( "aoc_upsc_smc3000.txt" ), "", 0 }, now + 12s );
    status = publishedProperty( app.messages(), "<setTextVector", "ups_status" );
    CHECK( status.getState() == INDI_OK );
    CHECK( status["error"].get().empty() );
    runtime = publishedProperty( app.messages(), "<setNumberVector", "battery_runtime" );
    CHECK( runtime.getState() == INDI_IDLE );
    CHECK( runtime["current"].get<double>() == -1 );
}

/// The two saved responses and synthetic partial replies preserve per-field availability.
TEST_CASE( "upsc replies preserve zero and missing measurements", "[upsMonitor]" )
{
    using namespace upsMonitorDetail;
    // clang-format off
#ifdef UPSMONITOR_TEST_DOXYGEN_REF
    MagAOX::app::upsMonitorDetail::parseVariables();
    MagAOX::app::upsMonitorDetail::sample();
    MagAOX::app::upsMonitorDetail::statusTokens();
#endif
    // clang-format on

    const auto rtcReply  = capture( "rtc_upsc_smc1500.txt" );
    const auto aocReply  = capture( "aoc_upsc_smc3000.txt" );
    const auto rtc       = parseVariables( rtcReply );
    const auto aoc       = parseVariables( aocReply );
    const auto rtcSample = sample( rtc, statusTokens( value( rtc, "ups.status" ) ) );
    const auto aocSample = sample( aoc, statusTokens( value( aoc, "ups.status" ) ) );
    CHECK( value( rtc, "device.part" ) == "SMC1500-2UC" );
    CHECK( value( aoc, "device.part" ) == "SMX3000LVNC" );
    CHECK( rtcSample.m_status == "OL" );
    CHECK( aocSample.m_status == "OL" );
    CHECK( rtcSample.m_inputQuality == "Acceptable" );
    CHECK( aocSample.m_inputQuality == "Acceptable" );
    CHECK( transferCount( value( rtc, "experimental.statistics.battery.transfers" ) ) == 140 );
    CHECK( transferCount( value( aoc, "experimental.statistics.battery.transfers" ) ) == 56 );
    telem_ups::messageT rtcRecord( rtcSample );
    telem_ups::messageT aocRecord( aocSample );
    const auto         *rtcData = GetTelem_ups_fb( rtcRecord.builder.GetBufferPointer() );
    const auto         *aocData = GetTelem_ups_fb( aocRecord.builder.GetBufferPointer() );
    CHECK( rtcData->load() == 0 );
    CHECK( rtcData->real_power() == 0 );
    CHECK( rtcData->apparent_power() == 0 );
    CHECK( rtcData->battery_runtime() == 86400 );
    CHECK_FALSE( aocData->battery_runtime() );
    CHECK( aocData->real_power() == 1261.41 );
    CHECK( aocData->apparent_power() == 1283.96 );

    const auto          partial     = parseVariables( "ups.status:  OB\tLB  OB\r\nups.alarm: Vendor: detail\r\n"
                                                      "battery.charge: 110\nbattery.runtime: 155\nups.load: nan\n"
                                                      "input.voltage: 42 junk\nbattery.voltage: inf\noutput.current: -1\n"
                                                      "device.unknown: ignored\n" );
    const auto          withRuntime = sample( partial, statusTokens( value( partial, "ups.status" ) ) );
    telem_ups::messageT partialRecord( withRuntime );
    const auto         *partialData = GetTelem_ups_fb( partialRecord.builder.GetBufferPointer() );
    CHECK( withRuntime.m_status == "LB OB" );
    CHECK( withRuntime.m_alarm == "Vendor: detail" );
    CHECK_FALSE( partialData->battery_charge() );
    CHECK( partialData->battery_runtime() == 155 );
    CHECK_FALSE( partialData->load() );
    CHECK_FALSE( partialData->input_voltage() );
    CHECK_FALSE( partialData->battery_voltage() );
    CHECK_FALSE( partialData->output_current() );
    const auto          minimal       = parseVariables( "ups.status: OB\nbattery.charge: 0\n" );
    const auto          minimalSample = sample( minimal, statusTokens( value( minimal, "ups.status" ) ) );
    telem_ups::messageT minimalRecord( minimalSample );
    const auto         *minimalData = GetTelem_ups_fb( minimalRecord.builder.GetBufferPointer() );
    CHECK( minimalSample.m_status == "OB" );
    CHECK( minimalData->battery_charge() == 0 );
    CHECK_FALSE( minimalData->battery_runtime() );
    CHECK( minimalSample.changed( withRuntime ) );

    const auto duplicate = parseVariables( "ups.status: OL\nups.status: OB\n" );
    CHECK( statusTokens( value( duplicate, "ups.status" ) ).empty() );
    CHECK( statusTokens( "\t  " ).empty() );
    CHECK( statusTokens( "OL\x01" ).empty() );
    CHECK_FALSE( transferCount( "18446744073709551616" ) );
    CHECK_FALSE( transferCount( "-1" ) );
}

/// A timeout or failed query invalidates the live sample and leaves power speech untouched.
TEST_CASE( "UPS polling recovers and reports verified transitions once", "[upsMonitor]" )
{
    monitorHarness app;
    // clang-format off
#ifdef UPSMONITOR_TEST_DOXYGEN_REF
    MagAOX::app::upsMonitor::accept();
    MagAOX::app::upsMonitor::poll();
    MagAOX::app::upsMonitor::notify();
    MagAOX::app::upsMonitor::updateSample();
    MagAOX::app::upsMonitor::checkRecordTimes();
#endif
    // clang-format on

    const auto start = monitorHarness::clockT::now();
    app.fakeClient( R"sh([ "$1" = mock@localhost ] || exit 2
printf 'Init SSL without certificate database\n' >&2
printf 'ups.status: OB\ninput.quality: Acceptable\nexperimental.statistics.battery.transfers: 55\n'
printf 'ups.model: Offline fixture\nexperimental.microlink.diag.slave_password_echo: test-only\n'
)sh" );
    app.poll( start );
    REQUIRE( app.m_sample );
    CHECK( app.m_sample->m_status == "OB" );
    CHECK( app.m_transfers == 55 );
    app.fakeClient( R"sh(printf 'ups.status: OL\n'
printf 'Init SSL without certificate database\nError: Data stale\n' >&2
exit 1
)sh" );
    app.poll( start + 1s );
    CHECK( app.m_sample->m_status == "OB" );
    app.poll( start + 2s );
    CHECK( app.m_sample->m_status.empty() );
    CHECK( app.m_sample->m_error.find( "Data stale" ) != std::string::npos );
    CHECK( app.m_outageReported );

    app.fakeClient( R"sh(printf 'Error: Connection failure: Connection refused\n' >&2
exit 1
)sh" );
    app.poll( start + 4s );
    CHECK( app.m_sample->m_error.find( "Connection refused" ) != std::string::npos );
    app.m_timeout = 0.15;
    app.fakeClient( "exec sleep 5" );
    const auto before = monitorHarness::clockT::now();
    app.poll( start + 6s );
    CHECK( monitorHarness::clockT::now() - before < 2s );
    CHECK( app.m_sample->m_error == "upsc timed out" );

    const auto reapDeadline = monitorHarness::clockT::now() + 2s;

    while( app.m_command.pending() && monitorHarness::clockT::now() < reapDeadline )
    {
        std::this_thread::sleep_for( 1ms );
    }

    REQUIRE_FALSE( app.m_command.pending() );
    app.m_timeout = 1;
    app.m_upsc += ".missing";
    app.poll( start + 8s );
    CHECK( app.m_sample->m_error.starts_with( "could not start upsc" ) );

    app.fakeClient( R"sh(printf 'ups.status: OB\nexperimental.statistics.battery.transfers: 56\n')sh" );
    app.poll( start + 10s );
    CHECK_FALSE( app.m_outageReported );
    CHECK( app.m_transfers == 56 );
    CHECK( app.state() == stateCodes::READY );

    const auto ok = boundedCommand::status::success;
    app.accept( { ok, "ups.status: OB LB ALARM\nups.alarm: Temperature: high\n", "", 0 }, start + 11s );
    app.accept( { ok, "ups.status: LB OB ALARM\nups.alarm: Temperature: high\n", "", 0 }, start + 12s );
    app.accept( { ok, "ups.status: OL CHRG VENDOR\nexperimental.statistics.battery.transfers: 0\n", "", 0 },
                start + 13s );
    app.accept( { ok, "ups.status: OL BOOST\nups.alarm: Test alarm\n", "", 0 }, start + 14s );
    app.accept( { ok, "ups.status: OL BOOST\n", "", 0 }, start + 15s );
    // Force the normal periodic path due while the measurements remain unchanged.
    telem_ups::lastRecord = { 0, 0 };
    REQUIRE( app.checkRecordTimes() == 0 );
    app.flush();

    const auto &xml = app.messages();
    CHECK( countMessages( xml, "power_event", "on_battery" ) == 1 );
    CHECK( countMessages( xml, "power_event", "ac_restored" ) == 1 );
    CHECK( countMessages( xml, "<message", "data unavailable" ) == 1 );
    CHECK( countMessages( xml, "<message", "communication restored" ) == 1 );
    CHECK( countMessages( xml, "<message", "configuration" ) == 1 );
    CHECK( countMessages( xml, "<message", "device.model=Offline fixture" ) == 1 );
    CHECK( countMessages( xml, "<message", "test-only" ) == 0 );
    CHECK( countMessages( xml, "<message", "Init SSL" ) == 0 );
    CHECK( countMessages( xml, "<message", "battery transfers changed from 55 to 56" ) == 1 );
    CHECK( countMessages( xml, "<message", "battery transfers changed from 56 to 0" ) == 1 );
    CHECK( countMessages( xml, "<message", "alarm: Temperature: high" ) == 1 );
    CHECK( countMessages( xml, "<message", "alarm: Test alarm" ) == 1 );
    CHECK( countMessages( xml, "<message", "low battery cleared" ) == 1 );

    auto       logs        = app.records( false, text_log::eventCode );
    const auto hasPriority = [&]( const std::string &needle, flatlogs::logPrioT level )
    {
        return std::any_of(
            logs.begin(),
            logs.end(),
            [&]( const auto &record )
            {
                return flatlogs::logHeader::logLevel( record.get() ) == level &&
                       text_log::message( flatlogs::logHeader::messageBuffer( record.get() ) ).find( needle ) !=
                           std::string::npos;
            } );
    };
    CHECK( hasPriority( "is on battery", logPrio::LOG_WARNING ) );
    CHECK( hasPriority( "low battery", logPrio::LOG_ALERT ) );
    CHECK( hasPriority( "AC power restored", logPrio::LOG_NOTICE ) );
    CHECK( hasPriority( "Data stale", logPrio::LOG_WARNING ) );

    auto telemetry = app.records( true, telem_ups::eventCode );
    REQUIRE( telemetry.size() == 8 );
    const auto last = GetTelem_ups_fb( flatlogs::logHeader::messageBuffer( telemetry.back().get() ) );
    CHECK( last->status()->str() == "BOOST OL" );
    CHECK_FALSE( last->battery_runtime() );
    CHECK_FALSE( last->input_quality()->size() );
}

/// Initial NUT WAIT samples stay unavailable during grace and recovery cannot announce AC without an OB sample.
TEST_CASE( "UPS startup WAIT has a bounded grace period", "[upsMonitor]" )
{
    monitorHarness         app;
    const auto             start = monitorHarness::clockT::now();
    boundedCommand::result wait{ boundedCommand::status::success, "ups.status: WAIT\nbattery.charge: 55\n", "", 0 };
    app.accept( wait, start );
    REQUIRE( app.m_sample );
    CHECK( app.m_sample->m_status.empty() );
    CHECK_FALSE( app.m_outageReported );
    app.accept( wait, start + 9s );
    CHECK_FALSE( app.m_outageReported );
    app.accept( wait, start + 10s );
    CHECK( app.m_outageReported );
    app.accept( { boundedCommand::status::success, "ups.status: OL\n", "", 0 }, start + 12s );
    CHECK_FALSE( app.m_outageReported );
    app.accept( wait, start + 13s );
    CHECK( app.m_outageReported );
    app.flush();
    CHECK( countMessages( app.messages(), "power_event", "event" ) == 0 );
    CHECK( countMessages( app.messages(), "<message", "data unavailable" ) == 2 );
    CHECK( countMessages( app.messages(), "<message", "communication restored" ) == 1 );
}

/// Validate query settings before a command can run.
TEST_CASE( "UPS config requires a valid target and positive timing", "[upsMonitor]" )
{
    // clang-format off
#ifdef UPSMONITOR_TEST_DOXYGEN_REF
    MagAOX::app::upsMonitor::loadConfigImpl();
#endif
    // clang-format on
    monitorHarness app;

    SECTION( "complete settings" )
    {
        REQUIRE( app.loadSettings( "target=smc1500@localhost:3493\nupsc=/opt/ups/bin/upsc\ninterval=3\ntimeout=.5" ) ==
                 0 );
        CHECK( app.m_target == "smc1500@localhost:3493" );
        CHECK( app.m_upsc == "/opt/ups/bin/upsc" );
        CHECK( app.m_interval == 3 );
        CHECK( app.m_timeout == 0.5 );
    }

    SECTION( "invalid target" )
    {
        CHECK( app.loadSettings( "target=-l" ) < 0 );
    }

    SECTION( "relative executable" )
    {
        CHECK( app.loadSettings( "target=smc1500\nupsc=bin/upsc" ) < 0 );
    }

    SECTION( "invalid timing" )
    {
        CHECK( app.loadSettings( "target=smc1500\ninterval=0" ) < 0 );
    }
}

/// Logger registration, formatting and member access preserve optional values and reject invalid records.
TEST_CASE( "UPS telemetry is readable through the registered logger", "[upsMonitor][telem_ups]" )
{
    const auto vars   = upsMonitorDetail::parseVariables( "ups.status: OL\nups.load: 0\ninput.quality: Acceptable\n" );
    auto       sample = upsMonitorDetail::sample( vars, { "OL" } );
    telem_ups::messageT  message( sample );
    flatlogs::bufferPtrT record;
    REQUIRE( flatlogs::logHeader::createLog<telem_ups>( record, { 1, 0 }, message, logPrio::LOG_TELEM ) == 0 );
    REQUIRE( logVerify( telem_ups::eventCode,
                        flatlogs::logHeader::messageBuffer( record.get() ),
                        flatlogs::logHeader::msgLen( record.get() ) ) );

    auto      *payload  = flatlogs::logHeader::messageBuffer( record.get() );
    const auto rendered = telem_ups::msgString( payload, flatlogs::logHeader::msgLen( record.get() ) );
    CHECK( rendered.find( "ups.load=0 %" ) != rendered.npos );
    CHECK( rendered.find( "input.quality=\"Acceptable\"" ) != rendered.npos );
    CHECK( rendered.find( "battery.runtime" ) == rendered.npos );

    auto load = logMemberAccessor( telem_ups::eventCode, "load" );
    REQUIRE( load.valType == logMeta::valTypes::Double );
    CHECK( reinterpret_cast<double ( * )( void * )>( load.accessor )( payload ) == 0 );
    auto runtime = logMemberAccessor( telem_ups::eventCode, "battery_runtime" );
    REQUIRE( runtime.valType == logMeta::valTypes::Double );
    CHECK_FALSE( mx::math::isFinite( reinterpret_cast<double ( * )( void * )>( runtime.accessor )( payload ) ) );
    CHECK( logMemberAccessor( telem_ups::eventCode, "unknown" ).accessor == nullptr );
    CHECK_FALSE( telem_ups::verify( flatlogs::logHeader::messageBuffer( record ), 1 ) );
    sample.m_error = "timed out";
    telem_ups::messageT conflicting( sample );
    REQUIRE( flatlogs::logHeader::createLog<telem_ups>( record, { 1, 0 }, conflicting, logPrio::LOG_TELEM ) == 0 );
    CHECK_FALSE( logVerify( telem_ups::eventCode,
                            flatlogs::logHeader::messageBuffer( record.get() ),
                            flatlogs::logHeader::msgLen( record.get() ) ) );
}

} // namespace upsMonitorTest
} // namespace libXWCTest
