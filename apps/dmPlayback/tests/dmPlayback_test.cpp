/** \file dmPlayback_test.cpp
 * \brief Catch2 tests for the dmPlayback app.
 *
 * \ingroup dmPlayback_files
 */

#include "../../../tests/testXWC.hpp"

#include "../dmPlayback.hpp"

#include <filesystem>
#include <unistd.h>

using namespace MagAOX::app;

/// \cond DOXYGEN_SUPPRESS_TEST_HARNESS
namespace MagAOX
{
namespace app
{
/// Expose the playback state without starting the shmim monitor or INDI.
class dmPlayback_test : public dmPlayback
{
  public:
    using dmPlayback::m_frame;
    using dmPlayback::m_lastWoofer;
    using dmPlayback::m_loadedFile;
    using dmPlayback::m_loop;
    using dmPlayback::m_playing;
    using dmPlayback::m_tweeterChannel;
    using dmPlayback::m_tweeterCube;
    using dmPlayback::m_windex;
    using dmPlayback::m_wooferChannel;
    using dmPlayback::m_wooferCube;
    using dmPlayback::playFrame;
    using dmPlayback::startPlayback;
    using dmPlayback::stopPlayback;

    /// Name the stand-in channels.
    dmPlayback_test()
    {
        m_tweeterChannel = "dmPlayback_test_tweeter";
        m_wooferChannel  = "dmPlayback_test_woofer";
    }
};
} // namespace app
} // namespace MagAOX
/// \endcond

namespace libXWCTest
{

/// Namespace for `dmPlayback` unit tests.
/** \ingroup dmPlayback_unit_test
 */
namespace dmPlaybackTest
{

/// \cond DOXYGEN_SUPPRESS_TEST_HARNESS

/// Point MILK_SHM_DIR at a private directory, so no instrument stream is touched, and restore it on destruction.
struct privateShmDir
{
    std::filesystem::path dir; ///< The private directory, also used for playback files.

    std::string saved; ///< The previous MILK_SHM_DIR.

    bool hadSaved{ false }; ///< Whether MILK_SHM_DIR was set before.

    /// Create the directory and set MILK_SHM_DIR.
    privateShmDir()
    {
        dir = std::filesystem::temp_directory_path() / ( "dmPlayback_test_" + std::to_string( getpid() ) );
        std::filesystem::create_directories( dir );

        const char *old = getenv( "MILK_SHM_DIR" );
        hadSaved        = old != nullptr;
        saved           = old ? old : "";
        setenv( "MILK_SHM_DIR", dir.c_str(), 1 );
    }

    /// Restore MILK_SHM_DIR and remove the directory.
    ~privateShmDir()
    {
        if( hadSaved )
        {
            setenv( "MILK_SHM_DIR", saved.c_str(), 1 );
        }
        else
        {
            unsetenv( "MILK_SHM_DIR" );
        }

        std::filesystem::remove_all( dir );
    }
};

/// Append one named image extension to an open FITS file.
void writeExtension( fitsfile          *fptr,     /**< [in] the open file */
                     const std::string &extname,  /**< [in] the EXTNAME */
                     int                bitpix,   /**< [in] the cfitsio BITPIX code */
                     int                datatype, /**< [in] the cfitsio data type of \p data */
                     std::vector<long>  naxes,    /**< [in] the axis lengths, NAXIS1 first */
                     void              *data      /**< [in] the pixels */
)
{
    int  status = 0;
    long n      = 1;

    for( long a : naxes )
    {
        n *= a;
    }

    fits_create_img( fptr, bitpix, naxes.size(), naxes.data(), &status );
    fits_write_key_str( fptr, "EXTNAME", extname.c_str(), nullptr, &status );
    fits_write_img( fptr, datatype, 1, n, data, &status );

    REQUIRE( status == 0 );
}

/// Write a playback file with a 2x2 tweeter cube whose pixels equal frame+1, a 3x3 woofer cube whose pixels equal
/// 10*(frame+1), and the given WINDEX.
std::string writePlayback( const std::filesystem::path &dir,     /**< [in] directory for the file */
                           const std::string           &name,    /**< [in] the file name */
                           long                         nTweeter, /**< [in] number of tweeter frames */
                           long                         nWoofer,  /**< [in] number of woofer frames */
                           std::vector<int>             windex    /**< [in] the woofer frame for each tweeter frame */
)
{
    const std::string path = ( dir / name ).string();

    std::vector<float> tweeter( 4 * nTweeter );
    std::vector<float> woofer( 9 * nWoofer );

    for( size_t n = 0; n < tweeter.size(); ++n )
    {
        tweeter[n] = n / 4 + 1;
    }

    for( size_t n = 0; n < woofer.size(); ++n )
    {
        woofer[n] = 10 * ( n / 9 + 1 );
    }

    fitsfile *fptr   = nullptr;
    int       status = 0;
    fits_create_file( &fptr, ( "!" + path ).c_str(), &status );
    fits_create_img( fptr, FLOAT_IMG, 0, nullptr, &status );
    REQUIRE( status == 0 );

    writeExtension( fptr, "TWEETER", FLOAT_IMG, TFLOAT, { 2, 2, nTweeter }, tweeter.data() );
    writeExtension( fptr, "WOOFER", FLOAT_IMG, TFLOAT, { 3, 3, nWoofer }, woofer.data() );
    writeExtension( fptr, "WINDEX", LONG_IMG, TINT, { static_cast<long>( windex.size() ), 1 }, windex.data() );

    fits_close_file( fptr, &status );
    REQUIRE( status == 0 );

    return path;
}

/// \endcond

/// Load a playback file, rejecting inconsistent files without replacing loaded data.
/** \ingroup dmPlayback_unit_test */
TEST_CASE( "dmPlayback loads and validates a playback file", "[dmPlayback]" )
{
    // clang-format off
    #ifdef DMPLAYBACK_TEST_DOXYGEN_REF
    dmPlayback::loadPlayback;
    #endif
    // clang-format on

    privateShmDir   shm;
    dmPlayback_test app;

    const std::string good = writePlayback( shm.dir, "good.fits", 3, 2, { 0, 0, 1 } );

    REQUIRE( app.loadPlayback( good ) == 0 );
    REQUIRE( app.m_loadedFile == good );
    REQUIRE( app.m_tweeterCube.rows() == 2 );
    REQUIRE( app.m_tweeterCube.planes() == 3 );
    REQUIRE( app.m_wooferCube.rows() == 3 );
    REQUIRE( app.m_wooferCube.planes() == 2 );
    REQUIRE( app.m_windex == std::vector<int>{ 0, 0, 1 } );
    REQUIRE( app.m_tweeterCube.image( 2 )( 1, 1 ) == 3 );
    REQUIRE( app.m_wooferCube.image( 1 )( 2, 2 ) == 20 );

    SECTION( "WINDEX length must match the tweeter frames" )
    {
        REQUIRE( app.loadPlayback( writePlayback( shm.dir, "short.fits", 3, 2, { 0, 1 } ) ) < 0 );
    }

    SECTION( "WINDEX must refer to existing woofer frames" )
    {
        REQUIRE( app.loadPlayback( writePlayback( shm.dir, "range.fits", 3, 2, { 0, 2, 1 } ) ) < 0 );
        REQUIRE( app.loadPlayback( writePlayback( shm.dir, "neg.fits", 3, 2, { -1, 0, 1 } ) ) < 0 );
    }

    SECTION( "a missing file is rejected" )
    {
        REQUIRE( app.loadPlayback( ( shm.dir / "missing.fits" ).string() ) < 0 );
    }

    SECTION( "loading is refused while playing" )
    {
        app.m_playing = true;
        REQUIRE( app.loadPlayback( good ) < 0 );
        app.m_playing = false;
    }

    REQUIRE( app.m_loadedFile == good );
    REQUIRE( app.m_windex.size() == 3 );
}

/// Write a tweeter frame every trigger and a woofer frame only when WINDEX changes, then stop and zero at the end.
/** \ingroup dmPlayback_unit_test */
TEST_CASE( "dmPlayback plays both channels in lockstep and zeroes at the end", "[dmPlayback]" )
{
    // clang-format off
    #ifdef DMPLAYBACK_TEST_DOXYGEN_REF
    dmPlayback::startPlayback;
    dmPlayback::playFrame;
    dmPlayback::stopPlayback;
    #endif
    // clang-format on

    privateShmDir   shm;
    dmPlayback_test app;

    mx::improc::milkImage<float> tweeter;
    mx::improc::milkImage<float> woofer;
    tweeter.create( app.m_tweeterChannel, 2, 2 );
    woofer.create( app.m_wooferChannel, 3, 3 );

    REQUIRE( app.loadPlayback( writePlayback( shm.dir, "play.fits", 3, 2, { 0, 0, 1 } ) ) == 0 );

    const uint64_t t0 = tweeter.cnt0();
    const uint64_t w0 = woofer.cnt0();

    REQUIRE( app.startPlayback() == 0 );
    REQUIRE( app.m_playing );
    REQUIRE( tweeter.cnt0() == t0 ); // nothing is written until the first trigger

    app.playFrame();
    REQUIRE( tweeter.cnt0() == t0 + 1 );
    REQUIRE( woofer.cnt0() == w0 + 1 );
    REQUIRE( tweeter()( 0, 0 ) == 1 );
    REQUIRE( woofer()( 0, 0 ) == 10 );

    app.playFrame();
    REQUIRE( tweeter.cnt0() == t0 + 2 );
    REQUIRE( woofer.cnt0() == w0 + 1 ); // same woofer frame, not rewritten
    REQUIRE( tweeter()( 1, 1 ) == 2 );

    SECTION( "stops and zeroes after the last frame" )
    {
        app.playFrame();
        REQUIRE( !app.m_playing );
        REQUIRE( tweeter.cnt0() == t0 + 4 ); // last frame, then zero
        REQUIRE( woofer.cnt0() == w0 + 3 );  // woofer frame 1, then zero
        REQUIRE( tweeter().isZero() );
        REQUIRE( woofer().isZero() );
    }

    SECTION( "wraps when looping" )
    {
        app.m_loop = true;
        app.playFrame();
        REQUIRE( app.m_playing );
        REQUIRE( app.m_frame == 0 );
        REQUIRE( woofer()( 0, 0 ) == 20 );

        app.playFrame();
        REQUIRE( tweeter()( 0, 0 ) == 1 );
        REQUIRE( woofer()( 0, 0 ) == 10 ); // woofer frame 0 is written again after the wrap
        REQUIRE( woofer.cnt0() == w0 + 3 );
    }

    SECTION( "stopping zeroes both channels" )
    {
        app.stopPlayback();
        REQUIRE( !app.m_playing );
        REQUIRE( tweeter().isZero() );
        REQUIRE( woofer().isZero() );
    }
}

/// Refuse to start when nothing is loaded or a channel does not match the loaded frames.
/** \ingroup dmPlayback_unit_test */
TEST_CASE( "dmPlayback refuses to start on mismatched channels", "[dmPlayback]" )
{
    // clang-format off
    #ifdef DMPLAYBACK_TEST_DOXYGEN_REF
    dmPlayback::startPlayback;
    #endif
    // clang-format on

    privateShmDir   shm;
    dmPlayback_test app;

    mx::improc::milkImage<float> tweeter;
    mx::improc::milkImage<float> woofer;
    tweeter.create( app.m_tweeterChannel, 2, 2 );
    woofer.create( app.m_wooferChannel, 2, 2 ); // the woofer frames are 3x3

    REQUIRE( app.startPlayback() < 0 ); // nothing loaded

    REQUIRE( app.loadPlayback( writePlayback( shm.dir, "size.fits", 3, 2, { 0, 0, 1 } ) ) == 0 );
    REQUIRE( app.startPlayback() < 0 );
    REQUIRE( !app.m_playing );

    app.m_wooferChannel = "dmPlayback_test_missing";
    REQUIRE( app.startPlayback() < 0 );
    REQUIRE( !app.m_playing );
}

} // namespace dmPlaybackTest
} // namespace libXWCTest
