/** \file logdump_test.cpp
 * \brief Catch2 tests for the logdump utility: v1/v2 files, damaged entries, and complete and incrementally appended
 * records.
 *
 * \ingroup logdump_files
 */

#include "../../tests/testXWC.hpp"

#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <sstream>
#include <string>
#include <thread>

// libMagAOX is included before fread is redirected, so only logdump's own reads go through the test hook.
#include "../../libMagAOX/libMagAOX.hpp"

namespace libXWCTest
{
namespace logdumpTest
{
/// \cond LOGDUMP_TEST_HARNESS
/// Append the next producer fragment immediately after a reader observes an incomplete record.
static std::function<void()> afterShortRead;

/// Preserve real stdio reads while exposing a deterministic producer/consumer boundary.
size_t readFile( void  *buffer /**< [out] Read destination. */,
                 size_t size /**< [in] Element size. */,
                 size_t count /**< [in] Requested element count. */,
                 FILE  *file /**< [in] Open local input file. */ )
{
    size_t received = std::fread( buffer, size, count, file );

    if( received < count && afterShortRead )
    {
        afterShortRead();
    }

    return received;
}

/// Append the next producer fragment when the reader seeks back to an incomplete record.
int seekFile( FILE  *file /**< [in] Open local input file. */,
              off_t  offset /**< [in] Offset to seek to. */,
              int    whence /**< [in] SEEK_SET, SEEK_CUR or SEEK_END. */ )
{
    off_t before = ftello( file );
    int   rv     = fseeko( file, offset, whence );

    if( rv == 0 && whence == SEEK_SET && offset < before && afterShortRead )
    {
        afterShortRead();
    }

    return rv;
}
/// \endcond
} // namespace logdumpTest
} // namespace libXWCTest

#define fread libXWCTest::logdumpTest::readFile
#define fseeko libXWCTest::logdumpTest::seekFile
#include "../logdump/logdump.hpp"
#undef fseeko
#undef fread

#include "../../libMagAOX/logger/tests/logTestFiles.hpp"

namespace libXWCTest
{

/** \defgroup logdump_unit_test logdump Unit Tests
 * \brief Unit tests for the logdump utility.
 *
 * \ingroup application_unit_test
 */

/// Namespace for `logdump` unit tests.
/** \ingroup logdump_unit_test
 */
namespace logdumpTest
{

using libXWCTest::loggerTest::cerrCapture;
using libXWCTest::loggerTest::fileBytes;
using libXWCTest::loggerTest::tempDir;
using libXWCTest::loggerTest::testEntry;
using libXWCTest::loggerTest::unknownCode;
using libXWCTest::loggerTest::writeLogFile;

/// Test harness exposing logdump's settings and running it on files.
/** \cond logdump_test_harness
 */
class logdumpHarness : public logdump
{
  public:
    using logdump::m_dir;
    using logdump::m_ext;
    using logdump::m_file;
    using logdump::m_fileCheckInterval;
    using logdump::m_follow;
    using logdump::m_jsonMode;
    using logdump::m_keepGoing;
    using logdump::m_pauseTime;
    using logdump::m_prefixes;
    using logdump::m_time;

    /// Run execute(), capturing what it prints.
    int run( std::string &out, /**< [out] what was printed to std::cout */
             std::string &err  /**< [out] what was printed to std::cerr */
    )
    {
        std::ostringstream outs;
        std::ostringstream errs;
        std::streambuf    *oldOut = std::cout.rdbuf( outs.rdbuf() );
        std::streambuf    *oldErr = std::cerr.rdbuf( errs.rdbuf() );

        int rv = execute();

        std::cout.rdbuf( oldOut );
        std::cerr.rdbuf( oldErr );

        out = outs.str();
        err = errs.str();

        return rv;
    }
};

/// Count the occurrences of a string in another.
size_t countOf( const std::string &s,   /**< [in] the string to search */
                const std::string &what /**< [in] the string to count */
)
{
    size_t n = 0;
    for( size_t pos = s.find( what ); pos != std::string::npos; pos = s.find( what, pos + what.size() ) )
    {
        ++n;
    }
    return n;
}

/** \endcond
 */

/// The same entries written as v1 and as v2 are printed identically, and a folder of both is read in time order.
/**
 * \ingroup logdump_unit_test
 */
TEST_CASE( "logdump reads v1 and v2 files", "[logdump]" )
{
    // clang-format off
    #ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
    listLogFiles();
    #endif
    // clang-format on

    const time_t t0 = 1732000000;

    tempDir                td( "logdump_versions" );
    std::vector<size_t>    offs;
    std::vector<testEntry> entries = { { t0, 0, "alpha" }, { t0 + 1, 0, "beta" }, { t0 + 2, 0, "gamma" } };

    auto v1 = writeLogFile( td.m_path, "dev1", "binlog", t0, 0, fileBytes( offs, flatlogs::logVersion1, entries ) );
    auto v2 = writeLogFile(
        td.m_path,
        "dev1",
        "binlog2",
        t0 + 10,
        0,
        fileBytes( offs, flatlogs::logVersion2, { { t0 + 10, 0, "delta" }, { t0 + 11, 0, "epsilon" } } ) );

    SECTION( "a v2 file prints the same as the equivalent v1 file, in text and JSON" )
    {
        tempDir td2( "logdump_same" );
        auto    w2 =
            writeLogFile( td2.m_path, "dev1", "binlog2", t0, 0, fileBytes( offs, flatlogs::logVersion2, entries ) );

        for( bool json : { false, true } )
        {
            logdumpHarness a;
            a.m_file     = v1.fullName();
            a.m_jsonMode = json;
            std::string out1, err1;
            REQUIRE( a.run( out1, err1 ) == 0 );

            logdumpHarness b;
            b.m_file     = w2.fullName();
            b.m_jsonMode = json;
            std::string out2, err2;
            REQUIRE( b.run( out2, err2 ) == 0 );

            REQUIRE( out1 == out2 );
            REQUIRE( countOf( out1, "alpha" ) == 1 );
            REQUIRE( countOf( out1, "gamma" ) == 1 );
        }
    }

    SECTION( "a folder with both extensions is read in time order" )
    {
        logdumpHarness ld;
        ld.m_dir      = td.m_path;
        ld.m_prefixes = { "dev1" };
        ld.m_ext      = ".binlog";

        std::string out, err;
        REQUIRE( ld.run( out, err ) == 0 );

        size_t a = out.find( "alpha" );
        size_t g = out.find( "gamma" );
        size_t d = out.find( "delta" );
        size_t e = out.find( "epsilon" );
        REQUIRE( a != std::string::npos );
        REQUIRE( a < g );
        REQUIRE( g < d );
        REQUIRE( d < e );
    }

    SECTION( "the time-span mode reads each file by its own version" )
    {
        logdumpHarness ld;
        ld.m_dir      = td.m_path;
        ld.m_prefixes = { "dev1" };
        ld.m_ext      = ".binlog";
        ld.m_time     = true;

        std::string out, err;
        REQUIRE( ld.run( out, err ) == 0 );

        // One line per file: name, first time, last time, span, number of entries.
        REQUIRE( out.find( v1.fullName() + " " ) != std::string::npos );
        REQUIRE( out.find( v2.fullName() + " " ) != std::string::npos );
        REQUIRE( out.find( " 2 3\n" ) != std::string::npos );
        REQUIRE( out.find( " 1 2\n" ) != std::string::npos );
    }
}

/// Damaged entries stop logdump by default, and are reported and skipped with --keepGoing.
/**
 * \ingroup logdump_unit_test
 */
TEST_CASE( "logdump and damaged entries", "[logdump]" )
{
    // clang-format off
    #ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::checkEntry();
    logdump::findRestart();
    #endif
    // clang-format on

    const time_t t0 = 1732000000;

    tempDir             td( "logdump_damage" );
    std::vector<size_t> offs;

    std::vector<testEntry> six = { { t0, 0, "one" },
                                   { t0 + 1, 0, "two" },
                                   { t0 + 2, 0, "three" },
                                   { t0 + 3, 0, "four" },
                                   { t0 + 4, 0, "five" },
                                   { t0 + 5, 0, "six" } };

    SECTION( "a v2 checksum failure stops with the reason, or is skipped with --keepGoing" )
    {
        std::vector<char> bytes = fileBytes( offs, flatlogs::logVersion2, six );
        bytes[offs[2] + flatlogs::logHeaderV2::headerSize( bytes.data() + offs[2] ) + 4] ^= 0x01;
        auto f = writeLogFile( td.m_path, "dev1", "binlog2", t0, 0, bytes );

        logdumpHarness ld;
        ld.m_file = f.fullName();
        std::string out, err;
        REQUIRE( ld.run( out, err ) == -1 );
        REQUIRE( countOf( err, "at byte=" + std::to_string( offs[2] ) + " (reason: checksum)" ) == 1 );
        REQUIRE( out.find( "two" ) != std::string::npos );
        REQUIRE( out.find( "four" ) == std::string::npos );

        logdumpHarness kg;
        kg.m_file      = f.fullName();
        kg.m_keepGoing = true;
        REQUIRE( kg.run( out, err ) == -1 );
        REQUIRE( countOf( err,
                          "skipped damaged entry (code=10) at byte=" + std::to_string( offs[2] ) +
                              " (reason: checksum); resumed at byte=" + std::to_string( offs[3] ) ) == 1 );
        REQUIRE( out.find( "three" ) == std::string::npos );
        REQUIRE( out.find( "six" ) != std::string::npos );
    }

    SECTION( "a v1 file with a damaged length mid-file still fails, and --keepGoing recovers" )
    {
        std::vector<char> bytes = fileBytes( offs, flatlogs::logVersion1, six );
        bytes[offs[1] + 11] += 7; // the one-byte message length of entry two
        auto f = writeLogFile( td.m_path, "dev1", "binlog", t0, 0, bytes );

        logdumpHarness ld;
        ld.m_file = f.fullName();
        std::string out, err;
        REQUIRE( ld.run( out, err ) == -1 );
        REQUIRE( countOf( err, "File possibly corrupt.  Exiting." ) == 1 );

        logdumpHarness kg;
        kg.m_file      = f.fullName();
        kg.m_keepGoing = true;
        REQUIRE( kg.run( out, err ) == -1 );
        REQUIRE( countOf( err, "skipped damaged entry" ) >= 1 );
        REQUIRE( out.find( "one" ) != std::string::npos );
        REQUIRE( out.find( "six" ) != std::string::npos );
    }

    SECTION( "a damaged length claiming more than the file holds is damage when good entries follow" )
    {
        std::vector<char> bytes = fileBytes( offs, flatlogs::logVersion1, six );
        bytes[offs[1] + 11]     = static_cast<char>( 250 );
        auto f                  = writeLogFile( td.m_path, "dev1", "binlog", t0, 0, bytes );

        logdumpHarness ld;
        ld.m_file = f.fullName();
        std::string out, err;
        REQUIRE( ld.run( out, err ) == -1 );
        REQUIRE( countOf( err, "at byte=" + std::to_string( offs[1] ) + " (reason: structure)" ) == 1 );
    }

    SECTION( "a final entry cut short by the end of the file is a warning, not damage" )
    {
        std::vector<char> bytes = fileBytes( offs, flatlogs::logVersion2, six );
        bytes.resize( bytes.size() - 3 );
        auto f = writeLogFile( td.m_path, "dev1", "binlog2", t0, 0, bytes );

        logdumpHarness ld;
        ld.m_file = f.fullName();
        std::string out, err;
        REQUIRE( ld.run( out, err ) == 0 );
        REQUIRE( countOf( err, "incomplete final entry at byte=" + std::to_string( offs[5] ) ) == 1 );
        REQUIRE( out.find( "five" ) != std::string::npos );
        REQUIRE( out.find( "six" ) == std::string::npos );
    }

    SECTION( "--keepGoing can't be combined with --follow" )
    {
        logdumpHarness ld;
        ld.m_file      = "unused";
        ld.m_keepGoing = true;
        ld.m_follow    = true;
        std::string out, err;
        REQUIRE( ld.run( out, err ) == -1 );
        REQUIRE( countOf( err, "--keepGoing can't be used with --follow" ) == 1 );
    }
}

/// Entries of a type this build doesn't know are printed with the standard prefix in text, and left out of JSON.
/**
 * \ingroup logdump_unit_test
 */
TEST_CASE( "logdump and unknown log types", "[logdump]" )
{
    // clang-format off
    #ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::printLogBuff();
    logdump::printLogJson();
    #endif
    // clang-format on

    const time_t t0 = 1732000000;

    tempDir             td( "logdump_unknown" );
    std::vector<size_t> offs;

    for( flatlogs::logVersionT version : { flatlogs::logVersion1, flatlogs::logVersion2 } )
    {
        auto f = writeLogFile(
            td.m_path,
            "dev1",
            version == flatlogs::logVersion1 ? "binlog" : "binlog2",
            t0 + version * 100,
            0,
            fileBytes(
                offs, version, { { t0, 0, "known" }, { t0 + 1, 0, "u", unknownCode }, { t0 + 2, 0, "after" } } ) );

        logdumpHarness txt;
        txt.m_file = f.fullName();
        std::string out, err;
        REQUIRE( txt.run( out, err ) == 0 );
        REQUIRE( countOf( out, " Unknown log type: 65000" ) == 1 );
        REQUIRE( out.find( "after" ) != std::string::npos );
        REQUIRE( countOf( err, "1 entries of log type 65000, which this build doesn't know, were printed" ) == 1 );

        logdumpHarness json;
        json.m_file     = f.fullName();
        json.m_jsonMode = true;
        REQUIRE( json.run( out, err ) == 0 );
        REQUIRE( countOf( out, "\n" ) == 2 );
        REQUIRE( out.find( "65000" ) == std::string::npos );
        REQUIRE( countOf( err, "were left out of the JSON output" ) == 1 );
    }
}

/// Reading one entry at a time: an entry written in two halves is waited for, not misread.
/**
 * \ingroup logdump_unit_test
 */
TEST_CASE( "logdump reads an entry written in two halves", "[logdump]" )
{
    // clang-format off
    #ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::readEntry();
    #endif
    // clang-format on

    tempDir td( "logdump_halves" );

    for( flatlogs::logVersionT version : { flatlogs::logVersion1, flatlogs::logVersion2 } )
    {
        std::vector<size_t> offs;
        std::vector<char>   bytes = fileBytes( offs, version, { { 1732000000, 0, "halves" } } );

        for( size_t half : { size_t( 5 ), size_t( 14 ), bytes.size() - 1 } )
        {
            std::string path = td.m_path + "/halves_" + std::to_string( version ) + "_" + std::to_string( half );

            FILE *w = fopen( path.c_str(), "wb" );
            fwrite( bytes.data(), 1, half, w );
            fflush( w );

            FILE             *r = fopen( path.c_str(), "rb" );
            std::vector<char> buff;
            size_t            entrySize = 0;
            REQUIRE( logdump::readEntry( entrySize, buff, r, version ) == logdump::readResult::incomplete );
            REQUIRE( ftello( r ) == 0 );

            fwrite( bytes.data() + half, 1, bytes.size() - half, w );
            fflush( w );
            clearerr( r );

            REQUIRE( logdump::readEntry( entrySize, buff, r, version ) == logdump::readResult::entry );
            REQUIRE( entrySize == bytes.size() );
            REQUIRE( flatlogs::parseEntry( buff.data(), entrySize, version ).msg != nullptr );
            REQUIRE( logdump::readEntry( entrySize, buff, r, version ) == logdump::readResult::end );

            fclose( r );
            fclose( w );
        }
    }
}

/// In follow mode an entry still being written is waited for, and a damaged length is caught once good entries follow.
/**
 * \ingroup logdump_unit_test
 */
TEST_CASE( "logdump follow mode and damaged lengths", "[logdump]" )
{
    // clang-format off
    #ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
    logdump::findRestart();
    #endif
    // clang-format on

    const time_t t0 = 1732000000;

    tempDir td( "logdump_follow" );

    std::vector<size_t> offs;
    std::vector<char>   first = fileBytes( offs, flatlogs::logVersion1, { { t0, 0, "first" } } );
    auto                f     = writeLogFile( td.m_path, "dev1", "binlog", t0, 0, first );

    // Runs in a detached thread, so a failure can't hang the test; the harness is deliberately not freed.
    logdumpHarness *ld      = new logdumpHarness;
    ld->m_dir               = td.m_path;
    ld->m_prefixes          = { "dev1" };
    ld->m_ext               = ".binlog";
    ld->m_follow            = true;
    ld->m_pauseTime         = 10;
    ld->m_fileCheckInterval = 2;

    std::promise<int> done;
    std::future<int>  result = done.get_future();
    std::string      *out    = new std::string;
    std::string      *err    = new std::string;
    std::thread( [ld, out, err, &done]() { done.set_value( ld->run( *out, *err ) ); } ).detach();

    auto append = []( const std::string &path, const std::vector<char> &bytes, size_t from, size_t to )
    {
        FILE *w = fopen( path.c_str(), "ab" );
        fwrite( bytes.data() + from, 1, to - from, w );
        fclose( w );
    };

    // An entry written in three parts, slowly: the file grows while the entry is incomplete, but no good entry
    // follows it, so it is waited for, not reported.
    std::vector<char> slow = fileBytes( offs, flatlogs::logVersion1, { { t0 + 1, 0, "slowly written entry" } } );
    std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
    append( f.fullName(), slow, 0, 6 );
    std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
    append( f.fullName(), slow, 6, 20 );
    std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );
    append( f.fullName(), slow, 20, slow.size() );
    std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );

    REQUIRE( result.wait_for( std::chrono::milliseconds( 0 ) ) == std::future_status::timeout );

    // Then an entry whose length claims more than the file holds, followed by good entries.
    size_t            damagedAt = first.size() + slow.size();
    std::vector<char> more      = fileBytes(
        offs,
        flatlogs::logVersion1,
        { { t0 + 2, 0, "damaged" }, { t0 + 3, 0, "good1" }, { t0 + 4, 0, "good2" }, { t0 + 5, 0, "good3" } } );
    more[offs[0] + 11] = static_cast<char>( 250 );
    append( f.fullName(), more, 0, more.size() );

    REQUIRE( result.wait_for( std::chrono::seconds( 10 ) ) == std::future_status::ready );
    REQUIRE( result.get() == -1 );
    REQUIRE( out->find( "slowly written entry" ) != std::string::npos );
    REQUIRE( countOf( *err, "at byte=" + std::to_string( damagedAt ) + " (reason: structure)" ) == 1 );
}

/// In follow mode, a new file of the v2 extension in the same folder is picked up and read as v2: the cutover moment.
/**
 * \ingroup logdump_unit_test
 */
TEST_CASE( "logdump follow mode moves on to a newer v2 file", "[logdump]" )
{
    // clang-format off
    #ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
    listLogFiles();
    #endif
    // clang-format on

    const time_t t0 = 1732000000;

    tempDir td( "logdump_follow_cutover" );

    std::vector<size_t> offs;
    writeLogFile(
        td.m_path, "dev1", "bintel", t0, 0, fileBytes( offs, flatlogs::logVersion1, { { t0, 0, "last v1 entry" } } ) );

    // Runs in a detached thread, so a failure can't hang the test; the harness is deliberately not freed.
    logdumpHarness *ld      = new logdumpHarness;
    ld->m_dir               = td.m_path;
    ld->m_prefixes          = { "dev1" };
    ld->m_ext               = ".bintel";
    ld->m_follow            = true;
    ld->m_pauseTime         = 10;
    ld->m_fileCheckInterval = 2;

    std::promise<int> done;
    std::future<int>  result = done.get_future();
    std::string      *out    = new std::string;
    std::string      *err    = new std::string;
    std::thread( [ld, out, err, &done]() { done.set_value( ld->run( *out, *err ) ); } ).detach();

    std::this_thread::sleep_for( std::chrono::milliseconds( 100 ) );

    // The cutover: the writer starts a .bintel2 file in the same folder.
    std::vector<char> v2 = fileBytes(
        offs,
        flatlogs::logVersion2,
        { { t0 + 10, 0, "first v2 entry" }, { t0 + 11, 0, "second v2 entry" }, { t0 + 12, 0, "damaged v2 entry" } } );

    // The last entry fails its checksum, which only a file read as v2 can detect; it ends the run with 255.
    v2[offs[2] + flatlogs::logHeaderV2::headerSize( v2.data() + offs[2] ) + 4] ^= 0x01;

    auto f2 = writeLogFile( td.m_path, "dev1", "bintel2", t0 + 10, 0, v2 );

    REQUIRE( result.wait_for( std::chrono::seconds( 10 ) ) == std::future_status::ready );
    REQUIRE( result.get() == -1 );
    REQUIRE( out->find( "first v2 entry" ) != std::string::npos );
    REQUIRE( out->find( "second v2 entry" ) != std::string::npos );
    REQUIRE( countOf( *err,
                      f2.fullName() + " failed verification on code=10 at byte=" + std::to_string( offs[2] ) +
                          " (reason: checksum)" ) == 1 );
}


/// \cond LOGDUMP_TEST_HARNESS
/// Expose offline reader configuration without starting an application or instrument service.
class Reader : public logdump
{
  public:
    using logdump::m_codes;
    using logdump::m_dir;
    using logdump::m_ext;
    using logdump::m_file;
    using logdump::m_fileCheckInterval;
    using logdump::m_follow;
    using logdump::m_level;
    using logdump::m_nfiles;
    using logdump::m_pauseTime;
    using logdump::m_prefixes;
    using logdump::m_time;
};

/// Own temporary local files, output capture and the short-read append barrier.
struct Fixture
{
    std::string             m_directory; ///< Unique directory owned by this fixture.
    std::string             m_path;      ///< Current local input file.
    std::ostringstream      m_output;    ///< Captured complete-record output.
    std::ostringstream      m_errors;    ///< Captured input diagnostics.
    std::streambuf         *m_stdout;    ///< Original output buffer restored at destruction.
    std::streambuf         *m_stderr;    ///< Original diagnostic buffer restored at destruction.
    std::deque<std::string> m_fragments; ///< Producer fragments appended at successive short reads.
    Reader                  m_reader;    ///< Reader configured only for the fixture file.

    /// Create an isolated file and capture the reader's streams.
    Fixture();

    /// Restore streams and remove only the directory owned by this fixture.
    ~Fixture();

    /// Replace the input with a complete or intentionally unfinished capture.
    void write( const std::string &bytes /**< [in] Initial file contents. */ );

    /// Supply producer fragments only after the consumer has actually observed a short read.
    void follow();
};

Fixture::Fixture()
{
    char        directory[] = "/tmp/logdump-test-XXXXXX";
    const char *created     = mkdtemp( directory );
    REQUIRE( created != nullptr );
    m_directory                  = created;
    m_path                       = m_directory + "/input" + logExtensionForVersion( ".bintel", flatlogs::logVersionDefault );
    m_reader.m_file              = m_path;
    m_reader.m_pauseTime         = 0;
    m_reader.m_fileCheckInterval = 1;
    m_reader.m_level             = logPrio::LOG_TELEM;
    m_stdout                     = std::cout.rdbuf( m_output.rdbuf() );
    m_stderr                     = std::cerr.rdbuf( m_errors.rdbuf() );
}

Fixture::~Fixture()
{
    afterShortRead = {};
    std::cout.rdbuf( m_stdout );
    std::cerr.rdbuf( m_stderr );
    std::filesystem::remove_all( m_directory );
}

void Fixture::write( const std::string &bytes )
{
    std::ofstream file( m_path, std::ios::binary );
    file.write( bytes.data(), bytes.size() );
    REQUIRE( file.good() );
}

void Fixture::follow()
{
    m_reader.m_follow = true;
    afterShortRead    = [&]()
    {
        REQUIRE_FALSE( m_fragments.empty() );
        std::ofstream file( m_path, std::ios::binary | std::ios::app );
        const auto   &fragment = m_fragments.front();
        file.write( fragment.data(), fragment.size() );
        REQUIRE( file.good() );
        file.close();
        m_fragments.pop_front();
    };
}

/// Serialize a registered FlatBuffer log without retaining a binary fixture.
std::string record( size_t             size /**< [in] Text message length. */,
                    flatlogs::logPrioT priority = logPrio::LOG_INFO /**< [in] Record priority. */ )
{
    flatlogs::bufferPtrT buffer;
    text_log::messageT   message( std::string( size, 'x' ) );
    flatlogs::logHeader::createLog<text_log>( buffer, { 1793395297, 123456789 }, message, priority );
    return { buffer.get(), flatlogs::logHeader::totalSize( buffer ) };
}

/// Preserve complete record framing while invalidating its FlatBuffer root.
/** The checksum is recomputed afterwards, so the entry fails logdump's message check rather than its checksum.
 */
std::string malformed()
{
    auto   bytes  = record( 20 );
    size_t hSz    = flatlogs::logHeader::headerSize( bytes.data() );
    size_t msgLen = flatlogs::logHeader::msgLen( bytes.data() );
    std::fill( bytes.begin() + hSz, bytes.begin() + hSz + msgLen, 0 );
    flatlogs::logHeader::setCRC( bytes.data() );
    return bytes;
}
/// \endcond

/** \brief Finite readers omit an incomplete base header, extended header or payload without corruption diagnostics. */
TEST_CASE( "logdump ignores unfinished finite tails", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
#endif
    // clang-format on
    size_t  split    = GENERATE( size_t( 1 ), size_t( 11 ), size_t( 12 ), size_t( 13 ), size_t( 14 ), size_t( 8192 ) );
    auto    complete = record( 20 );
    auto    unfinished = record( GENERATE( size_t( 11000 ), size_t( 70000 ) ) );
    Fixture fixture;
    fixture.write( complete + unfinished.substr( 0, split ) );

    REQUIRE( fixture.m_reader.execute() == 0 );
    const auto output = fixture.m_output.str();
    REQUIRE( std::count( output.begin(), output.end(), '\n' ) == 1 );
    REQUIRE( fixture.m_errors.str().find( "failed verification" ) == std::string::npos );
}

/** \brief Follow mode retains fragments across split base headers, both extended lengths and an 8192-byte append. */
TEST_CASE( "logdump waits for complete appended records", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
#endif
    // clang-format on
    size_t  length   = GENERATE( size_t( 11000 ), size_t( 70000 ) );
    auto    complete = record( length );
    size_t  header   = flatlogs::logHeader::headerSize( complete.data() );
    Fixture fixture;
    fixture.write( complete.substr( 0, 5 ) );
    fixture.m_fragments = { complete.substr( 5, 7 ),
                            complete.substr( 12, 1 ),
                            complete.substr( 13, header - 13 ),
                            complete.substr( header, 8192 - header ),
                            complete.substr( 8192 ),
                            malformed() };
    fixture.follow();

    // The complete malformed sentinel stops follow mode after the valid record has been emitted.
    REQUIRE( fixture.m_reader.execute() == -1 );
    REQUIRE( fixture.m_fragments.empty() );
    const auto output = fixture.m_output.str();
    REQUIRE( std::count( output.begin(), output.end(), '\n' ) == 1 );
    REQUIRE( output.find( std::string( length, 'x' ) ) != std::string::npos );
    REQUIRE( fixture.m_errors.str().find( "at byte=" + std::to_string( complete.size() ) + " (" ) != std::string::npos );
}

/** \brief Rotation drains a newly completed old record before following a new file or date directory. */
TEST_CASE( "logdump drains completed tails during rotation", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
#endif
    // clang-format on
    bool    nextDay  = GENERATE( false, true );
    auto    complete = record( 11000 );
    Fixture fixture;
    auto    directory     = fixture.m_directory + "/testapp/2026_10_30";
    auto    nextDirectory = fixture.m_directory + ( nextDay ? "/testapp/2026_10_31" : "/testapp/2026_10_30" );
    std::filesystem::create_directories( directory );
    const std::string ext = logExtensionForVersion( ".bintel", flatlogs::logVersionDefault );
    fixture.m_path        = directory + "/testapp_20261030211221630583847" + ext;
    auto nextPath         = nextDirectory +
                    ( nextDay ? "/testapp_20261031211221630583847" : "/testapp_20261030211222630583847" ) + ext;
    fixture.write( complete.substr( 0, 8192 ) );
    fixture.m_reader.m_file.clear();
    fixture.m_reader.m_dir      = fixture.m_directory;
    fixture.m_reader.m_ext      = ".bintel";
    fixture.m_reader.m_prefixes = { "testapp" };
    fixture.m_reader.m_follow   = true;
    bool   appended             = false;
    size_t shortReads           = 0;
    afterShortRead              = [&]()
    {
        // Up to 4 polls of the old file before moving to the new one.
        REQUIRE( ++shortReads <= 4 );

        if( appended )
        {
            return;
        }

        std::ofstream tail( fixture.m_path, std::ios::binary | std::ios::app );
        tail.write( complete.data() + 8192, complete.size() - 8192 );
        REQUIRE( tail.good() );
        tail.close();
        std::filesystem::create_directories( nextDirectory );
        std::ofstream next( nextPath, std::ios::binary );
        auto          sentinel = malformed();
        next.write( sentinel.data(), sentinel.size() );
        REQUIRE( next.good() );
        appended = true;
    };

    REQUIRE( fixture.m_reader.execute() == -1 );
    REQUIRE( appended );
    const auto output = fixture.m_output.str();
    REQUIRE( std::count( output.begin(), output.end(), '\n' ) == 1 );
    REQUIRE( output.find( std::string( 11000, 'x' ) ) != std::string::npos );
    REQUIRE( fixture.m_errors.str().find( "Log " + nextPath + " failed verification" ) != std::string::npos );
    REQUIRE( fixture.m_errors.str().find( "at byte=0 (" ) != std::string::npos );
}

/** \brief Complete malformed records fail verification at physical offsets that include filtered records. */
TEST_CASE( "logdump reports physical offsets after filters", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
#endif
    // clang-format on
    auto                 excludedCode = record( 11000 );
    flatlogs::bufferPtrT alias( excludedCode.data(),
                                []( char * )
                                {
                                } );
    flatlogs::logHeader::eventCode( alias, eventCodes::USER_LOG );
    flatlogs::logHeader::setCRC( alias.get() ); // reseal the v2 checksum after editing the header
    auto    excludedPriority = record( 70000, logPrio::LOG_DEBUG2 );
    Fixture fixture;
    fixture.m_reader.m_codes = { eventCodes::TEXT_LOG };
    fixture.m_reader.m_level = logPrio::LOG_INFO;
    fixture.write( excludedCode + excludedPriority + malformed() );

    REQUIRE( fixture.m_reader.execute() == -1 );
    REQUIRE( fixture.m_output.str().empty() );
    auto offset = excludedCode.size() + excludedPriority.size();
    REQUIRE( fixture.m_errors.str().find( "at byte=" + std::to_string( offset ) + " (" ) != std::string::npos );
}

/** \brief Filtered entries wait for unfinished payloads before the next selected record is parsed. */
TEST_CASE( "logdump follows partial filtered records", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
#endif
    // clang-format on
    bool                 byCode   = GENERATE( false, true );
    auto                 filtered = record( 11000, byCode ? logPrio::LOG_INFO : logPrio::LOG_DEBUG2 );
    flatlogs::bufferPtrT alias( filtered.data(),
                                []( char * )
                                {
                                } );
    flatlogs::logHeader::eventCode( alias, byCode ? eventCodes::USER_LOG : eventCodes::TEXT_LOG );
    flatlogs::logHeader::setCRC( alias.get() ); // reseal the v2 checksum after editing the header
    auto    selected = record( 20 );
    Fixture fixture;
    fixture.m_reader.m_codes = { eventCodes::TEXT_LOG };
    fixture.m_reader.m_level = logPrio::LOG_INFO;
    fixture.write( filtered.substr( 0, 8192 ) );
    fixture.m_fragments = { filtered.substr( 8192 ), selected + malformed() };
    fixture.follow();

    REQUIRE( fixture.m_reader.execute() == -1 );
    REQUIRE( fixture.m_fragments.empty() );
    const auto output = fixture.m_output.str();
    REQUIRE( std::count( output.begin(), output.end(), '\n' ) == 1 );
    auto offset = filtered.size() + selected.size();
    REQUIRE( fixture.m_errors.str().find( "at byte=" + std::to_string( offset ) + " (" ) != std::string::npos );
}

/** \brief File discovery still applies the requested number of newest files. */
TEST_CASE( "logdump selects the requested newest files", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::execute();
#endif
    // clang-format on
    size_t  count = GENERATE( size_t( 1 ), size_t( 2 ), size_t( 0 ) );
    Fixture fixture;
    auto    directory = fixture.m_directory + "/testapp/2026_10_30";
    std::filesystem::create_directories( directory );

    for( size_t index = 0; index < 3; ++index )
    {
        fixture.m_path = directory + "/testapp_2026103021122" + std::to_string( index ) + "630583847" +
                         logExtensionForVersion( ".bintel", flatlogs::logVersionDefault );
        fixture.write( record( 20 ) );
    }

    fixture.m_reader.m_file.clear();
    fixture.m_reader.m_dir      = fixture.m_directory;
    fixture.m_reader.m_ext      = ".bintel";
    fixture.m_reader.m_prefixes = { "testapp" };
    fixture.m_reader.m_nfiles   = count;

    REQUIRE( fixture.m_reader.execute() == 0 );
    const auto output = fixture.m_output.str();
    REQUIRE( static_cast<size_t>( std::count( output.begin(), output.end(), '\n' ) ) == ( count ? count : 3 ) );
}

/** \brief Time-span mode counts only complete records and initializes a single-record span consistently. */
TEST_CASE( "logdump time spans exclude incomplete tails", "[logdump]" )
{
    // clang-format off
#ifdef LOGDUMP_TEST_DOXYGEN_REF
    logdump::gettimes( logs );
#endif
    // clang-format on
    size_t  split       = GENERATE( size_t( 0 ), size_t( 1 ), size_t( 13 ), size_t( 8192 ) );
    bool    hasComplete = GENERATE( false, true );
    Fixture fixture;
    fixture.m_reader.m_time = true;
    fixture.write( ( hasComplete ? record( 20 ) : "" ) + record( 11000 ).substr( 0, split ) );

    REQUIRE( fixture.m_reader.execute() == 0 );

    if( hasComplete )
    {
        REQUIRE( fixture.m_output.str().find( "Z 0 1\n" ) != std::string::npos );
    }
    else
    {
        REQUIRE( fixture.m_output.str().empty() );
    }

    REQUIRE( fixture.m_errors.str().find( "failed verification" ) == std::string::npos );
}
} // namespace logdumpTest
} // namespace libXWCTest
