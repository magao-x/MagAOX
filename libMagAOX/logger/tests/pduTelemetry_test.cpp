/** \file pduTelemetry_test.cpp
 * \brief Outlet/PDU FlatBuffer verification, accessors, generated dispatch, and FITS cards.
 * \ingroup logger_files
 */
#include "../../../tests/testXWC.hpp"
#include "../../libMagAOX.hpp"
#include "../generated/logMemberAccessor.hpp"
#include "logTestFiles.hpp"

namespace libXWCTest
{
namespace loggerTest
{
/** \defgroup pduTelemetry_unit_test Outlet and PDU Telemetry Tests
 * \ingroup unit_test
 */
namespace pduTelemetryTest
{
using namespace MagAOX::logger;
/// \cond DOXYGEN_SUPPRESS_TEST_HARNESS
/// Append an actual flatlog envelope to a device's log file for real metadata lookup.
template <class Type>
void append( logMap<>                      &map /**< [in/out] log map */,
             const std::string             &dir /**< [in] directory holding the log files */,
             const std::string             &device /**< [in] app name */,
             const typename Type::messageT &message /**< [in] actual FlatBuffer input */,
             unsigned                       seconds /**< [in] record timestamp */ )
{
    flatlogs::bufferPtrT buffer;
    REQUIRE( flatlogs::logHeader::createLog<Type>( buffer, { seconds, 0 }, message, flatlogs::logPrio::LOG_TELEM ) ==
             0 );
    appendLogFileEntry( map, dir, device, "bintel", buffer );
}
/// \endcond

/// Round-trip signed outlet states, including arbitrary vector length and missing/empty vectors.
/** \ingroup pduTelemetry_unit_test */
TEST_CASE( "Outlet telemetry retains numeric signed states and numbering", "[pduTelemetry]" )
{
    for( const auto &states :
         std::vector<std::vector<int8_t>>{ {}, { -1 }, { -1, 0, 1, 2 }, std::vector<int8_t>( 300, 2 ) } )
    {
        telem_outlet::messageT message( 1, states );
        auto                  *payload = message.builder.GetBufferPointer();
        REQUIRE( telem_outlet::first_outlet( payload ) == 1 );
        REQUIRE( telem_outlet::states( payload ) == states );
        REQUIRE(
            telem_outlet::msgString( payload, message.builder.GetSize() ).starts_with( "[outlet] first: 1 states: " ) );
        flatlogs::bufferPtrT buffer;
        REQUIRE( flatlogs::logHeader::createLog<telem_outlet>(
                     buffer, { 1, 0 }, message, flatlogs::logPrio::LOG_TELEM ) == 0 );
        REQUIRE( telem_outlet::verify( flatlogs::logHeader::messageBuffer( buffer ),
                                       flatlogs::logHeader::msgLen( buffer ) ) );
        REQUIRE( logVerify( telem_outlet::eventCode,
                            flatlogs::logHeader::messageBuffer( buffer.get() ),
                            flatlogs::logHeader::msgLen( buffer.get() ) ) );
        std::memset( flatlogs::logHeader::messageBuffer( buffer ), 0xff, 4 );
        REQUIRE( !telem_outlet::verify( flatlogs::logHeader::messageBuffer( buffer ),
                                        flatlogs::logHeader::msgLen( buffer ) ) );
    }
    telem_outlet::messageT missing( 0, {} );
    missing.builder.Clear();
    missing.builder.Finish( CreateTelem_outlet_fb( missing.builder, 0 ) );
    REQUIRE( telem_outlet::states( missing.builder.GetBufferPointer() ).empty() );
    REQUIRE( telem_outlet::stateString( missing.builder.GetBufferPointer() ).empty() );
    telem_outlet::messageT message( 0, { -1, 0, 1, 2 } );
    REQUIRE( telem_outlet::stateString( message.builder.GetBufferPointer() ) == "-1,0,1,2" );
    REQUIRE( telem_outlet::getAccessor( "absent" ).accessor == nullptr );
    REQUIRE( logMemberAccessor( telem_outlet::eventCode, "states" ).valType == logMeta::String );
    REQUIRE( logMemberAccessor( telem_outlet::eventCode, "first_outlet" ).valType == logMeta::UChar );
}

/// Verify electrical measurements, validity, units, all accessors, and corrupted-buffer rejection.
/** \ingroup pduTelemetry_unit_test */
TEST_CASE( "Electrical telemetry verifies samples and metadata dispatch", "[pduTelemetry]" )
{
    for( bool valid : { false, true } )
    {
        telem_pdu::messageT message( 60, 120, 4, valid );
        auto               *payload = message.builder.GetBufferPointer();
        REQUIRE( telem_pdu::frequency( payload ) == 60 );
        REQUIRE( telem_pdu::voltage( payload ) == 120 );
        REQUIRE( telem_pdu::current( payload ) == 4 );
        REQUIRE( telem_pdu::valid( payload ) == valid );
        REQUIRE( telem_pdu::msgString( payload, message.builder.GetSize() ).find( " Hz " ) != std::string::npos );
        flatlogs::bufferPtrT buffer;
        REQUIRE( flatlogs::logHeader::createLog<telem_pdu>( buffer, { 1, 0 }, message, flatlogs::logPrio::LOG_TELEM ) ==
                 0 );
        REQUIRE( telem_pdu::verify( flatlogs::logHeader::messageBuffer( buffer ),
                                    flatlogs::logHeader::msgLen( buffer ) ) );
        REQUIRE( logVerify( telem_pdu::eventCode,
                            flatlogs::logHeader::messageBuffer( buffer.get() ),
                            flatlogs::logHeader::msgLen( buffer.get() ) ) );
        std::memset( flatlogs::logHeader::messageBuffer( buffer ), 0xff, 4 );
        REQUIRE( !telem_pdu::verify( flatlogs::logHeader::messageBuffer( buffer ),
                                     flatlogs::logHeader::msgLen( buffer ) ) );
    }
    for( auto field : { "frequency", "voltage", "current", "valid" } )
    {
        auto metadata = logMemberAccessor( telem_pdu::eventCode, field );
        REQUIRE( metadata.accessor != nullptr );
        REQUIRE( metadata.metaType == logMeta::State );
    }
    REQUIRE( telem_pdu::getAccessor( "absent" ).accessor == nullptr );
}

/// Create real FITS cards using verified logs with state-based selection and large outlet strings.
/** \ingroup pduTelemetry_unit_test */
TEST_CASE( "PDU telemetry forms actual FITS metadata cards", "[pduTelemetry]" )
{
    tempDir                logs( "pduTelemetry_cards" );
    logMap<>               map;
    telem_outlet::messageT outlets( 1, { -1, 0, 1, 2 } );
    append<telem_outlet>( map, logs.m_path, "vpdu", outlets, testLogTime + 1 );
    append<telem_outlet>( map, logs.m_path, "vpdu", outlets, testLogTime + 20 );
    logEntryRecord prior;
    REQUIRE( map.getPriorEntry( prior, "vpdu", telem_outlet::eventCode, { testLogTime + 5, 0 } ) == 0 );
    INFO( "event " << prior.m_eventCode << " time " << prior.m_ts.time_s << " priority " << int( prior.m_prio )
                   << " size " << prior.m_entrySize << " bytes" );
    REQUIRE( prior.m_integrity == logIntegrity::verified );
    logMeta states( { "vpdu", telem_outlet::eventCode, "states" } );
    auto    card = states.card( map, { testLogTime + 5, 0 }, { testLogTime + 10, 0 } );
    REQUIRE( card.keyword().find( "vpdu OUTLET STATES" ) != std::string::npos );
    INFO( states.unavailableReason() );
    REQUIRE( card.valueStr() == "-1,0,1,2" );
    logMeta first( { "vpdu", telem_outlet::eventCode, "first_outlet" } );
    REQUIRE( first.card( map, { testLogTime + 5, 0 }, { testLogTime + 10, 0 } ).valueStr() == "1" );
    telem_pdu::messageT electrical( 60, 120, 4, true );
    append<telem_pdu>( map, logs.m_path, "pdu", electrical, testLogTime + 1 );
    append<telem_pdu>( map, logs.m_path, "pdu", electrical, testLogTime + 20 );
    for( const auto &[field, expected] : std::vector<std::pair<std::string, std::string>>{
             { "frequency", "60" }, { "voltage", "120" }, { "current", "4" }, { "valid", "1" } } )
    {
        logMeta value( { "pdu", telem_pdu::eventCode, field } );
        auto    measured = value.card( map, { testLogTime + 5, 0 }, { testLogTime + 10, 0 } );
        REQUIRE( measured.valueStr() == expected );
    }
    tempDir                largeLogs( "pduTelemetry_large" );
    logMap<>               large;
    telem_outlet::messageT many( 0, std::vector<int8_t>( 300, -1 ) );
    append<telem_outlet>( large, largeLogs.m_path, "vpdu", many, testLogTime + 1 );
    append<telem_outlet>( large, largeLogs.m_path, "vpdu", many, testLogTime + 20 );
    logMeta list( { "vpdu", telem_outlet::eventCode, "states" } );
    REQUIRE( list.card( large, { testLogTime + 5, 0 }, { testLogTime + 10, 0 } ).valueStr() ==
             telem_outlet::stateString( many.builder.GetBufferPointer() ) );
}
} // namespace pduTelemetryTest
} // namespace loggerTest
} // namespace libXWCTest
