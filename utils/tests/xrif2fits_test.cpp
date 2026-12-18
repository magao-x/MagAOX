/** \file xrif2fits_test.cpp
 * \brief Catch2 tests for the xrif2fits utility.
 *
 * \ingroup xrif2fits_files
 */

#include "../../tests/testXWC.hpp"

#include "../xrif2fits/xrif2fits.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace libXWCTest
{

/** \defgroup xrif2fits_unit_test xrif2fits Unit Tests
 * \brief Unit tests for the xrif2fits utility.
 *
 * \ingroup application_unit_test
 */

/// Namespace for `xrif2fits` unit tests.
/** \ingroup xrif2fits_unit_test
 */
namespace xrif2fitsTest
{

/** \cond xrif2fits_test_harness
 */
/// Expose the input files and metadata maps for offline discovery tests.
class xrif2fitsHarness : public xrif2fits
{
  public:
    using xrif2fits::config;
    using xrif2fits::m_fileNames;
    using xrif2fits::m_flat;
    using xrif2fits::m_logs;
    using xrif2fits::m_tels;

    /// Load telemetry maps for a synthetic archive interval.
    mx::error_t loadTelemetryMaps( const std::vector<std::string> &dirs /**< [in] telemetry source directories */ );
};

mx::error_t xrif2fitsHarness::loadTelemetryMaps( const std::vector<std::string> &dirs )
{
    MagAOX::file::stdFileName<XWC_DEFAULT_VERBOSITY> firstFile( "cam1/2024_11_19/cam1_20241119030000000000000.xrif" );
    MagAOX::file::stdFileName<XWC_DEFAULT_VERBOSITY> lastFile( "cam1/2024_11_19/cam1_20241119040000000000000.xrif" );

    return loadMetaFileMaps( m_tels, dirs, "cam1", ".bintel", firstFile, lastFile, "telemetry" );
}

/// Remove a temporary directory tree when a test section exits.
struct tempTree
{
    std::filesystem::path m_path; ///< Temporary directory path owned by this fixture.

    /// Create a unique directory for one test section.
    tempTree();

    /// Remove the temporary directory tree.
    ~tempTree();
};

tempTree::tempTree()
{
    std::string path = ( std::filesystem::temp_directory_path() / "xrif2fits-test-XXXXXX" ).string();
    REQUIRE( mkdtemp( path.data() ) != nullptr );
    m_path = path;
}

tempTree::~tempTree()
{
    std::filesystem::remove_all( m_path );
}
/** \endcond
 */

/// Verify that only the selected layout supplies camera archives, telemetry and logs.
/** \ingroup xrif2fits_unit_test
 */
TEST_CASE( "xrif2fits selects shared log and telemetry directories only on request", "[xrif2fits]" )
{
    // clang-format off
    #ifdef XRIF2FITS_TEST_DOXYGEN_REF
    xrif2fits::setupConfig();
    xrif2fits::loadConfig();
    xrif2fits::prepareFiles();
    xrif2fits::loadMetaFileMaps();
    #endif
    // clang-format on

    tempTree          tmp;
    xrif2fitsHarness  app;
    const bool        flat    = GENERATE( false, true );
    const auto        camera  = tmp.m_path / "rawimages" / "cam1";
    const auto        telem   = tmp.m_path / "telem";
    const auto        logs    = tmp.m_path / "logs";
    const std::string date    = "2024_11_19";
    const std::string archive = "cam1_20241119030000000000000.xrif";
    const std::string prefix  = "cam1_20241119025500000000000";

    for( const auto &dir : { camera, telem / "cam1", logs / "cam1" } )
    {
        std::filesystem::create_directories( dir / date );
    }

    std::ofstream( camera / archive ).close();
    std::ofstream( camera / date / archive ).close();

    const auto dated = std::filesystem::path( "cam1" ) / date;

    for( const auto &folder : { std::filesystem::path(), dated } )
    {
        std::ofstream( telem / folder / ( prefix + ".bintel" ) ).close();
        std::ofstream( logs / folder / ( prefix + ".binlog" ) ).close();
    }

    std::ofstream( telem / "cam1_other_20241119025600000000000.bintel" ).close();
    std::ofstream( logs / "cam1_20241119025700000000000.bintel" ).close();
    std::ofstream( telem / "cam1" / "cam1_20241119025800000000000.bintel" ).close();

    const auto  subdir     = flat ? "" : date;
    std::string input      = ( camera / subdir ).string();
    char        name[]     = "xrif2fits";
    char        dir[]      = "-d";
    char        time[]     = "-T";
    char        noHeader[] = "-N";
    char        option[]   = "--flat";
    char       *argv[]     = { name, dir, input.data(), time, noHeader, flat ? option : nullptr, nullptr };

    app.setupConfig();
    app.config.parseCommandLine( flat ? 6 : 5, argv );
    app.loadConfig();

    REQUIRE( app.prepareFiles() == mx::error_t::noerror );
    REQUIRE( app.m_fileNames.size() == 1 );

    const auto &file = app.m_fileNames.front();
    REQUIRE( file.fullName() == camera / subdir / archive );

    REQUIRE( app.loadMetaFileMaps( app.m_tels, { telem.string() }, "cam1", ".bintel", file, file, "telemetry" ) ==
             mx::error_t::noerror );
    REQUIRE( app.loadMetaFileMaps( app.m_logs, { logs.string() }, "cam1", ".binlog", file, file, "log" ) ==
             mx::error_t::noerror );

    const auto &telFiles = app.m_tels.m_appToFileMap.at( "cam1" );
    const auto &logFiles = app.m_logs.m_appToFileMap.at( "cam1" );
    const auto  folder   = flat ? std::filesystem::path() : dated;
    REQUIRE( telFiles.size() == 1 );
    REQUIRE( telFiles.begin()->fullName() == telem / folder / ( prefix + ".bintel" ) );
    REQUIRE( logFiles.size() == 1 );
    REQUIRE( logFiles.begin()->fullName() == logs / folder / ( prefix + ".binlog" ) );
}

/// Verify the search limits for flat telemetry, including coverage across midnight.
/** \ingroup xrif2fits_unit_test
 */
TEST_CASE( "xrif2fits bounds flat metadata by archive time", "[xrif2fits]" )
{
    // clang-format off
    #ifdef XRIF2FITS_TEST_DOXYGEN_REF
    xrif2fits::loadMetaFileMaps();
    MagAOX::logger::logMap<>::loadAppToFileMap();
    #endif
    // clang-format on

    tempTree         tmp;
    xrif2fitsHarness app;
    app.m_flat      = true;
    const auto &dir = tmp.m_path;

    std::ofstream( dir / "cam1_20230101000000000000000.bintel" ).close();
    std::ofstream( dir / "cam1_20241119033000000000000.bintel" ).close();
    std::ofstream( dir / "cam1_20241119050000000000000.bintel" ).close();
    std::ofstream( dir / "cam1_20241119060000000000000.bintel" ).close();

    SECTION( "no prior file within the search window is recoverable" )
    {
        REQUIRE( app.loadTelemetryMaps( { tmp.m_path.string() } ) == mx::error_t::noerror );
        REQUIRE_FALSE( app.hasTelemetry( "cam1" ) );
        REQUIRE( app.recoverableErrorCount() == 1 );
    }

    SECTION( "include the preceding file through the first file an hour past the archive" )
    {
        std::ofstream( dir / "cam1_20241118235900000000000.bintel" ).close();

        REQUIRE( app.loadTelemetryMaps( { tmp.m_path.string() } ) == mx::error_t::noerror );
        const auto &files = app.m_tels.m_appToFileMap.at( "cam1" );
        REQUIRE( files.size() == 3 );
        REQUIRE( files.begin()->baseName() == "cam1_20241118235900000000000.bintel" );
        REQUIRE( files.rbegin()->baseName() == "cam1_20241119050000000000000.bintel" );
        REQUIRE( app.recoverableErrorCount() == 0 );
    }

    SECTION( "use the latest file at least a minute before the archive" )
    {
        std::ofstream( dir / "cam1_20241119025800000000000.bintel" ).close();
        std::ofstream( dir / "cam1_20241119025900000000000.bintel" ).close();
        std::ofstream( dir / "cam1_20241119025930000000000.bintel" ).close();

        REQUIRE( app.loadTelemetryMaps( { tmp.m_path.string() } ) == mx::error_t::noerror );
        const auto &files = app.m_tels.m_appToFileMap.at( "cam1" );
        REQUIRE( files.size() == 4 );
        REQUIRE( files.begin()->baseName() == "cam1_20241119025900000000000.bintel" );
    }
}

/// Verify metadata source validation distinguishes missing directories from empty date ranges.
/**
 * \ingroup xrif2fits_unit_test
 */
TEST_CASE( "xrif2fits metadata source validation handles missing and empty directories", "[xrif2fits]" )
{
    // clang-format off
    #ifdef XRIF2FITS_TEST_DOXYGEN_REF
    xrif2fits::validateMetaSourceDir();
    xrif2fits::loadMetaFileMaps();
    #endif
    // clang-format on

    tempTree         tmp;
    xrif2fitsHarness app;

    SECTION( "missing configured source directory is fatal" )
    {
        app.m_flat       = GENERATE( false, true );
        mx::error_t errc = app.validateMetaSourceDir( ( tmp.m_path / "missing" ).string(), "cam1", "telemetry" );

        REQUIRE( errc == mx::error_t::dirnotfound );
    }

    SECTION( "flat roots need no device folder and unrelated devices do not provide coverage" )
    {
        app.m_flat = true;
        std::ofstream( tmp.m_path / "cam1_other_20241119025500000000000.bintel" ).close();

        REQUIRE( app.validateMetaSourceDir( tmp.m_path.string(), "cam1", "telemetry" ) == mx::error_t::noerror );
        REQUIRE( app.loadTelemetryMaps( { tmp.m_path.string() } ) == mx::error_t::noerror );
        REQUIRE_FALSE( app.hasTelemetry( "cam1" ) );
        REQUIRE( app.recoverableErrorCount() == 1 );
    }

    SECTION( "missing app subdirectory is fatal" )
    {
        std::filesystem::create_directories( tmp.m_path / "telemetry" );

        mx::error_t errc = app.validateMetaSourceDir( ( tmp.m_path / "telemetry" ).string(), "cam1", "telemetry" );

        REQUIRE( errc == mx::error_t::dirnotfound );
    }

    SECTION( "missing app subdirectory across all source directories is fatal" )
    {
        std::filesystem::create_directories( tmp.m_path / "telemetryLocal" );
        std::filesystem::create_directories( tmp.m_path / "telemetryNfs" );

        mx::error_t errc = app.loadTelemetryMaps(
            { ( tmp.m_path / "telemetryLocal" ).string(), ( tmp.m_path / "telemetryNfs" ).string() } );

        REQUIRE( errc == mx::error_t::dirnotfound );
    }

    SECTION( "app subdirectory only needs to exist in one source directory" )
    {
        std::filesystem::create_directories( tmp.m_path / "telemetryLocal" );
        std::filesystem::create_directories( tmp.m_path / "telemetryNfs" / "cam1" );

        mx::error_t errc = app.loadTelemetryMaps(
            { ( tmp.m_path / "telemetryLocal" ).string(), ( tmp.m_path / "telemetryNfs" ).string() } );

        REQUIRE( errc == mx::error_t::noerror );
        REQUIRE( app.hasTelemetry( "cam1" ) == false );
    }

    SECTION( "empty source entries are ignored when explicit source directories are present" )
    {
        std::filesystem::create_directories( tmp.m_path / "telemetryNfs" / "cam1" );

        mx::error_t errc = app.loadTelemetryMaps( { "", ( tmp.m_path / "telemetryNfs" ).string() } );

        REQUIRE( errc == mx::error_t::noerror );
        REQUIRE( app.hasTelemetry( "cam1" ) == false );
    }

    SECTION( "default dot entries are ignored when explicit source directories are present" )
    {
        std::filesystem::create_directories( tmp.m_path / "telemetryNfs" / "cam1" );

        mx::error_t errc = app.loadTelemetryMaps( { ".", ( tmp.m_path / "telemetryNfs" ).string() } );

        REQUIRE( errc == mx::error_t::noerror );
        REQUIRE( app.hasTelemetry( "cam1" ) == false );
    }

    SECTION( "existing app directory with no matching files is non-fatal" )
    {
        std::filesystem::create_directories( tmp.m_path / "telemetry" / "cam1" );

        mx::error_t errc = app.loadTelemetryMaps( { ( tmp.m_path / "telemetry" ).string() } );

        REQUIRE( errc == mx::error_t::noerror );
        REQUIRE( app.hasTelemetry( "cam1" ) == false );
    }
}

/// Verify unavailable log metadata is represented with the requested FITS-card value.
/**
 * \ingroup xrif2fits_unit_test
 */
TEST_CASE( "xrif2fits unavailable metadata cards use NOT AVAILABLE", "[xrif2fits]" )
{
    // clang-format off
    #ifdef XRIF2FITS_TEST_DOXYGEN_REF
    MagAOX::logger::logMeta::unavailableCard();
    MagAOX::logger::logMeta::unavailableValue();
    #endif
    // clang-format on

    MagAOX::logger::logMeta exptimeMeta(
        MagAOX::logger::logMetaSpec( "cam1", MagAOX::logger::telem_stdcam::eventCode, "exptime" ) );

    mx::fits::fitsHeaderCard<MagAOX::logger::logMeta::verboseT> card = exptimeMeta.unavailableCard();
    mx::error_t                                                 errc;

    REQUIRE( MagAOX::logger::logMeta::unavailableValue() == "NOT AVAILABLE" );
    REQUIRE( card.keyword() == "cam1 EXPTIME" );
    REQUIRE( card.value<std::string>( &errc ) == MagAOX::logger::logMeta::unavailableValue() );
    REQUIRE( errc == mx::error_t::noerror );
}

/// Verify empty loaded-log buffers fail lookup without dereferencing invalid memory.
/**
 * \ingroup xrif2fits_unit_test
 */
TEST_CASE( "xrif2fits log metadata lookup handles empty loaded buffers", "[xrif2fits]" )
{
    // clang-format off
    #ifdef XRIF2FITS_TEST_DOXYGEN_REF
    MagAOX::logger::logMap<>::getPriorLog();
    #endif
    // clang-format on

    MagAOX::logger::logMap<>                         logMap;
    MagAOX::file::stdFileName<XWC_DEFAULT_VERBOSITY> logFile( "cam1/1970_01_01/cam1_19700101000000000000000.bintel" );

    logMap.m_appToFileMap["cam1"].insert( logFile );

    char                *prior = nullptr;
    flatlogs::timespecX  ts{ 10, 0 };
    flatlogs::eventCodeT ev = MagAOX::logger::telem_stdcam::eventCode;
    int                  rv = logMap.getPriorLog( prior, "cam1", ev, ts );

    REQUIRE( rv == -1 );
    REQUIRE( prior == nullptr );
}

} // namespace xrif2fitsTest

} // namespace libXWCTest
