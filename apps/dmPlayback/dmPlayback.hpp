/** \file dmPlayback.hpp
 * \brief The MagAO-X lockstep woofer and tweeter command playback application.
 *
 * \ingroup dmPlayback_files
 */

#ifndef dmPlayback_hpp
#define dmPlayback_hpp

#include <mx/improc/eigenCube.hpp>
#include <mx/improc/milkImage.hpp>
#include <mx/ioutils/fits/fitsFile.hpp>

#include "../../libMagAOX/libMagAOX.hpp" // Note this is included on command line to trigger pch
#include "../../libMagAOX/common/streamCopy.hpp"
#include "../../magaox_git_version.h"

/** \defgroup dmPlayback
 * \brief Play recorded woofer and tweeter command sequences in lockstep.
 *
 * Plays a playback file prepared by `xdmplayback` onto one woofer and one tweeter dmcomb channel, advancing one
 * tweeter frame per trigger stream frame.
 *
 * <a href="../handbook/operating/software/apps/dmPlayback.html">Application Documentation</a>
 *
 * \ingroup apps
 *
 */

/** \defgroup dmPlayback_files
 * \ingroup dmPlayback
 */

namespace MagAOX
{
namespace app
{

/// Play recorded woofer and tweeter command sequences in lockstep on dmcomb channels.
/** Each trigger frame writes the next tweeter plane, and the woofer plane mapped to it by the `WINDEX` extension
 * whenever that mapping changes.  Both channels are written in the same trigger, so the two DMs start together and
 * cannot drift apart.
 *
 * \ingroup dmPlayback
 */
class dmPlayback : public MagAOXApp<true>, public dev::shmimMonitor<dmPlayback>
{
    // Give the test harness access.
    friend class dmPlayback_test;

    friend class dev::shmimMonitor<dmPlayback>;

    /// The base shmimMonitor type.
    typedef dev::shmimMonitor<dmPlayback> shmimMonitorT;

    /// Floating point type of the DM commands.
    typedef float realT;

  protected:
    /** \name Configurable Parameters
     *@{
     */

    std::string m_fileName; ///< Path to the multi-extension playback FITS file.

    bool m_loop{ false }; ///< Whether playback wraps to the first frame at the end of the file.

    std::string m_tweeterChannel; ///< Tweeter dmcomb channel receiving the tweeter frames, e.g. dm01disp07.

    std::string m_wooferChannel; ///< Woofer dmcomb channel receiving the woofer frames, e.g. dm00disp07.

    ///@}

    /** \name Playback Data
     *@{
     */

    mx::improc::eigenCube<realT> m_tweeterCube; ///< Tweeter frames, one per trigger.

    mx::improc::eigenCube<realT> m_wooferCube; ///< Woofer frames at their recorded rate.

    std::vector<int> m_windex; ///< Woofer plane to apply with each tweeter plane.

    std::string m_loadedFile; ///< File the playback data was loaded from, empty if none is loaded.

    ///@}

    /** \name Playback State
     *@{
     */

    mx::improc::milkImage<realT> m_tweeterStream; ///< The tweeter channel, opened at each start.

    mx::improc::milkImage<realT> m_wooferStream; ///< The woofer channel, opened at each start.

    bool m_playing{ false }; ///< Whether trigger frames advance playback.

    size_t m_frame{ 0 }; ///< Next tweeter plane to write.

    int m_lastWoofer{ -1 }; ///< Woofer plane last written, -1 if none since start.

    /// Guards the playback data and state between the trigger thread and INDI callbacks.
    std::mutex m_playMutex;

    ///@}

  public:
    /// Default c'tor.
    dmPlayback();

    /// D'tor, declared and defined for noexcept.
    ~dmPlayback() noexcept
    {
    }

    /// Register the application and shmimMonitor configuration options.
    virtual void setupConfig();

    /// Implementation of loadConfig logic, separated for testing.
    /**
     * \returns 0 on success
     * \returns -1 on error
     */
    int loadConfigImpl( mx::app::appConfigurator &_config /**< [in] an application configuration from which to load
                                                                    values*/ );

    /// Load the configuration.
    virtual void loadConfig();

    /// Load the configured playback file, register INDI properties, and start the shmim monitor.
    /**
     * \returns 0 on success
     * \returns -1 on error
     */
    virtual int appStartup();

    /// Implementation of the FSM for dmPlayback.
    /**
     * \returns 0 on no critical error
     * \returns -1 on an error requiring shutdown
     */
    virtual int appLogic();

    /// Stop any playback, zeroing the channels, and shut down the shmim monitor.
    /**
     * \returns 0 always
     */
    virtual int appShutdown();

    /// Allocate for a new trigger stream, which needs nothing since only its semaphore is used.
    /**
     * \returns 0 always
     */
    int allocate( const dev::shmimT &dummy /**< [in] tag to differentiate shmimMonitor parents.*/ );

    /// Write the next playback frame when playing.
    /**
     * \returns 0 always
     */
    int processImage( void              *curr_src, /**< [in] pointer to start of current frame.*/
                      const dev::shmimT &dummy     /**< [in] tag to differentiate shmimMonitor parents.*/
    );

    /// Read and validate a playback file, replacing the loaded playback data on success.
    /** Rejected while playing.
     *
     * \returns 0 on success
     * \returns -1 if the file could not be read or is inconsistent, leaving the loaded data unchanged
     */
    int loadPlayback( const std::string &fileName /**< [in] the playback file path */ );

  protected:
    /// Open both channels, check their sizes, and arm playback from the first frame.  Call with m_playMutex held.
    /**
     * \returns 0 on success
     * \returns -1 if nothing is loaded or a channel could not be opened or does not match the loaded frames
     */
    int startPlayback();

    /// Stop playback and zero both channels.  Call with m_playMutex held.
    void stopPlayback();

    /// Write the next tweeter plane, and the mapped woofer plane if it changed, then advance.  Call with m_playMutex
    /// held while playing.
    /** Stops, zeroing both channels, after the last frame unless looping.
     */
    void playFrame();

    /// Copy a frame into a channel and post it, which increments cnt0 so dmcomb applies it.
    static void writeChannel( mx::improc::milkImage<realT> &stream, /**< [in] the open channel */
                              const realT                  *src     /**< [in] the frame, sized to the channel */
    );

    /// Zero a channel and post it, if it is open.
    static void zeroChannel( mx::improc::milkImage<realT> &stream /**< [in] the channel */ );

    /** \name INDI Interface
     *
     * @{
     */

    pcf::IndiProperty m_indiP_play; ///< Toggle starting and stopping playback.

    pcf::IndiProperty m_indiP_loop; ///< Toggle wrapping at the end of the file.

    pcf::IndiProperty m_indiP_file; ///< Playback file, loaded on change while stopped.

    pcf::IndiProperty m_indiP_frame; ///< Read-only current frame and total frames.

    /// Start or stop playback.
    INDI_NEWCALLBACK_DECL( dmPlayback, m_indiP_play );

    /// Change whether playback wraps.
    INDI_NEWCALLBACK_DECL( dmPlayback, m_indiP_loop );

    /// Load a new playback file.
    INDI_NEWCALLBACK_DECL( dmPlayback, m_indiP_file );

    ///@}
};

inline dmPlayback::dmPlayback() : MagAOXApp( MAGAOX_CURRENT_SHA1, MAGAOX_REPO_MODIFIED )
{
    return;
}

inline void dmPlayback::setupConfig()
{
    SHMIMMONITOR_SETUP_CONFIG( config );

    config.add( "playback.file",
                "",
                "playback.file",
                argType::Required,
                "playback",
                "file",
                false,
                "string",
                "Path to the playback FITS file made by xdmplayback.  Can be changed at runtime via INDI." );

    config.add( "playback.loop",
                "",
                "playback.loop",
                argType::Required,
                "playback",
                "loop",
                false,
                "bool",
                "Wrap to the first frame at the end of the file instead of stopping.  Default false." );

    config.add( "tweeter.channel",
                "",
                "tweeter.channel",
                argType::Required,
                "tweeter",
                "channel",
                false,
                "string",
                "Tweeter dmcomb channel to write, e.g. dm01disp07.  Required." );

    config.add( "woofer.channel",
                "",
                "woofer.channel",
                argType::Required,
                "woofer",
                "channel",
                false,
                "string",
                "Woofer dmcomb channel to write, e.g. dm00disp07.  Required." );
}

inline int dmPlayback::loadConfigImpl( mx::app::appConfigurator &_config )
{
    SHMIMMONITOR_LOAD_CONFIG( _config );

    _config( m_fileName, "playback.file" );
    _config( m_loop, "playback.loop" );
    _config( m_tweeterChannel, "tweeter.channel" );
    _config( m_wooferChannel, "woofer.channel" );

    if( m_tweeterChannel.empty() || m_wooferChannel.empty() )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, "tweeter.channel and woofer.channel are required" } );
    }

    if( m_tweeterChannel == m_wooferChannel )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, "tweeter.channel and woofer.channel must differ" } );
    }

    return 0;
}

inline void dmPlayback::loadConfig()
{
    if( loadConfigImpl( config ) < 0 )
    {
        m_shutdown = true;
    }
}

inline int dmPlayback::appStartup()
{
    // A bad file is reported but not fatal, so a corrected file can be set over INDI.
    if( !m_fileName.empty() )
    {
        loadPlayback( m_fileName );
    }

    createStandardIndiToggleSw( m_indiP_play, "play", "Play" );

    if( registerIndiPropertyNew( m_indiP_play, INDI_NEWCALLBACK( m_indiP_play ) ) < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__ } );
    }

    createStandardIndiToggleSw( m_indiP_loop, "loop", "Loop" );
    m_indiP_loop["toggle"] = m_loop ? pcf::IndiElement::On : pcf::IndiElement::Off;

    if( registerIndiPropertyNew( m_indiP_loop, INDI_NEWCALLBACK( m_indiP_loop ) ) < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__ } );
    }

    createStandardIndiText( m_indiP_file, "file", "Playback File" );
    m_indiP_file["current"] = m_loadedFile;
    m_indiP_file["target"]  = m_fileName;

    if( registerIndiPropertyNew( m_indiP_file, INDI_NEWCALLBACK( m_indiP_file ) ) < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__ } );
    }

    createROIndiNumber( m_indiP_frame, "frame", "Frame" );
    m_indiP_frame.add( pcf::IndiElement( "current" ) );
    m_indiP_frame.add( pcf::IndiElement( "total" ) );
    m_indiP_frame["current"] = 0;
    m_indiP_frame["total"]   = m_tweeterCube.planes();

    if( registerIndiPropertyReadOnly( m_indiP_frame ) < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__ } );
    }

    SHMIMMONITOR_APP_STARTUP;

    state( stateCodes::READY );

    return 0;
}

inline int dmPlayback::appLogic()
{
    SHMIMMONITOR_APP_LOGIC;

    bool   playing;
    size_t frame;
    size_t total;

    { //mutex scope
        std::lock_guard<std::mutex> guard( m_playMutex );
        playing = m_playing;
        frame   = m_frame;
        total   = m_tweeterCube.planes();
    }

    state( playing ? stateCodes::OPERATING : stateCodes::READY );

    std::unique_lock<std::mutex> lock( m_indiMutex );

    SHMIMMONITOR_UPDATE_INDI;

    // Playback can stop on its own at the end of the file.
    updateSwitchIfChanged( m_indiP_play,
                           "toggle",
                           playing ? pcf::IndiElement::On : pcf::IndiElement::Off,
                           playing ? INDI_BUSY : INDI_IDLE );

    updateIfChanged( m_indiP_frame, "current", frame );
    updateIfChanged( m_indiP_frame, "total", total );

    return 0;
}

inline int dmPlayback::appShutdown()
{
    SHMIMMONITOR_APP_SHUTDOWN;

    std::lock_guard<std::mutex> guard( m_playMutex );

    if( m_playing )
    {
        stopPlayback();
    }

    return 0;
}

inline int dmPlayback::allocate( const dev::shmimT &dummy )
{
    static_cast<void>( dummy ); // be unused

    return 0;
}

inline int dmPlayback::processImage( void *curr_src, const dev::shmimT &dummy )
{
    static_cast<void>( curr_src ); // be unused
    static_cast<void>( dummy );    // be unused

    std::lock_guard<std::mutex> guard( m_playMutex );

    if( !m_playing )
    {
        return 0;
    }

    try
    {
        playFrame();
    }
    catch( const std::exception &e )
    {
        m_playing = false;
        log<software_error>( { __FILE__, __LINE__, std::string( "playback stopped: " ) + e.what() } );
    }

    return 0;
}

inline int dmPlayback::loadPlayback( const std::string &fileName )
{
    mx::improc::eigenCube<realT> tweeter;
    mx::improc::eigenCube<realT> woofer;
    mx::improc::eigenImage<int>  windex;

    // cfitsio extended file name syntax selects each extension by EXTNAME.
    mx::fits::fitsFile<realT> ff;
    mx::fits::fitsFile<int>   fi;

    if( ff.read( tweeter, fileName + "[TWEETER]" ) != mx::error_t::noerror ||
        ff.read( woofer, fileName + "[WOOFER]" ) != mx::error_t::noerror ||
        fi.read( windex, fileName + "[WINDEX]" ) != mx::error_t::noerror )
    {
        return log<software_error, -1>(
            { __FILE__, __LINE__, "could not read TWEETER, WOOFER and WINDEX from " + fileName } );
    }

    if( tweeter.planes() == 0 || woofer.planes() == 0 || windex.size() != tweeter.planes() )
    {
        return log<software_error, -1>( { __FILE__,
                                          __LINE__,
                                          std::format( "{}: need nonempty cubes and one WINDEX per tweeter frame, got "
                                                       "{} tweeter, {} woofer and {} WINDEX",
                                                       fileName,
                                                       tweeter.planes(),
                                                       woofer.planes(),
                                                       windex.size() ) } );
    }

    if( windex.minCoeff() < 0 || windex.maxCoeff() >= woofer.planes() )
    {
        return log<software_error, -1>(
            { __FILE__, __LINE__, fileName + ": WINDEX refers to a woofer frame outside the WOOFER cube" } );
    }

    std::lock_guard<std::mutex> guard( m_playMutex );

    if( m_playing )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, "cannot load a playback file while playing" } );
    }

    m_tweeterCube = std::move( tweeter );
    m_wooferCube  = std::move( woofer );
    m_windex.assign( windex.data(), windex.data() + windex.size() );
    m_loadedFile = fileName;
    m_frame      = 0;

    log<text_log>( std::format( "loaded {}: {} tweeter frames, {} woofer frames",
                                fileName,
                                m_tweeterCube.planes(),
                                m_wooferCube.planes() ) );

    return 0;
}

inline int dmPlayback::startPlayback()
{
    if( m_loadedFile.empty() )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, "no playback file is loaded" } );
    }

    try
    {
        m_tweeterStream.open( m_tweeterChannel );
        m_wooferStream.open( m_wooferChannel );
    }
    catch( const std::exception &e )
    {
        return log<software_error, -1>( { __FILE__, __LINE__, std::string( "opening DM channels: " ) + e.what() } );
    }

    if( m_tweeterStream.rows() != m_tweeterCube.rows() || m_tweeterStream.cols() != m_tweeterCube.cols() ||
        m_wooferStream.rows() != m_wooferCube.rows() || m_wooferStream.cols() != m_wooferCube.cols() )
    {
        return log<software_error, -1>( { __FILE__,
                                          __LINE__,
                                          std::format( "frame size mismatch: tweeter {}x{} vs {} {}x{}, woofer {}x{} "
                                                       "vs {} {}x{}",
                                                       m_tweeterCube.rows(),
                                                       m_tweeterCube.cols(),
                                                       m_tweeterChannel,
                                                       m_tweeterStream.rows(),
                                                       m_tweeterStream.cols(),
                                                       m_wooferCube.rows(),
                                                       m_wooferCube.cols(),
                                                       m_wooferChannel,
                                                       m_wooferStream.rows(),
                                                       m_wooferStream.cols() ) } );
    }

    // dmcomb only applies a channel when its cnt0 changes.
    m_tweeterStream.passive( false );
    m_wooferStream.passive( false );

    m_frame      = 0;
    m_lastWoofer = -1;
    m_playing    = true;

    log<text_log>( "started playback of " + m_loadedFile, logPrio::LOG_NOTICE );

    return 0;
}

inline void dmPlayback::stopPlayback()
{
    m_playing = false;

    try
    {
        zeroChannel( m_tweeterStream );
        zeroChannel( m_wooferStream );
    }
    catch( const std::exception &e )
    {
        log<software_error>( { __FILE__, __LINE__, std::string( "zeroing DM channels: " ) + e.what() } );
    }

    log<text_log>( std::format( "stopped playback at frame {}", m_frame ), logPrio::LOG_NOTICE );
}

inline void dmPlayback::playFrame()
{
    writeChannel( m_tweeterStream, m_tweeterCube.image( m_frame ).data() );

    const int woofer = m_windex[m_frame];

    if( woofer != m_lastWoofer )
    {
        writeChannel( m_wooferStream, m_wooferCube.image( woofer ).data() );
        m_lastWoofer = woofer;
    }

    ++m_frame;

    if( m_frame < static_cast<size_t>( m_tweeterCube.planes() ) )
    {
        return;
    }

    if( m_loop )
    {
        m_frame = 0;
        return;
    }

    stopPlayback();
}

inline void dmPlayback::writeChannel( mx::improc::milkImage<realT> &stream, const realT *src )
{
    stream.setWrite( true );
    streamCopy( stream.data(), src, stream.rows() * stream.cols() * sizeof( realT ) );
    stream.post();
}

inline void dmPlayback::zeroChannel( mx::improc::milkImage<realT> &stream )
{
    if( !stream.valid() )
    {
        return;
    }

    stream.setWrite( true );
    stream().setZero();
    stream.post();
}

INDI_NEWCALLBACK_DEFN( dmPlayback, m_indiP_play )( const pcf::IndiProperty &ipRecv )
{
    INDI_VALIDATE_CALLBACK_PROPS( m_indiP_play, ipRecv );

    if( !ipRecv.find( "toggle" ) )
    {
        return 0;
    }

    const bool requested = ipRecv["toggle"].getSwitchState() == pcf::IndiElement::On;

    std::lock_guard<std::mutex> guard( m_playMutex );

    if( requested && !m_playing )
    {
        startPlayback();
    }
    else if( !requested && m_playing )
    {
        stopPlayback();
    }

    return 0;
}

INDI_NEWCALLBACK_DEFN( dmPlayback, m_indiP_loop )( const pcf::IndiProperty &ipRecv )
{
    INDI_VALIDATE_CALLBACK_PROPS( m_indiP_loop, ipRecv );

    if( !ipRecv.find( "toggle" ) )
    {
        return 0;
    }

    const bool loop = ipRecv["toggle"].getSwitchState() == pcf::IndiElement::On;

    { //mutex scope
        std::lock_guard<std::mutex> guard( m_playMutex );
        m_loop = loop;
    }

    std::lock_guard<std::mutex> guard( m_indiMutex );
    updateSwitchIfChanged( m_indiP_loop, "toggle", loop ? pcf::IndiElement::On : pcf::IndiElement::Off, INDI_IDLE );

    return 0;
}

INDI_NEWCALLBACK_DEFN( dmPlayback, m_indiP_file )( const pcf::IndiProperty &ipRecv )
{
    INDI_VALIDATE_CALLBACK_PROPS( m_indiP_file, ipRecv );

    std::string target;

    if( indiTargetUpdate( m_indiP_file, target, ipRecv, true ) < 0 )
    {
        return log<software_error, -1>( { __FILE__, __LINE__ } );
    }

    if( loadPlayback( target ) == 0 )
    {
        m_fileName = target;
    }

    std::string loaded;

    { //mutex scope
        std::lock_guard<std::mutex> guard( m_playMutex );
        loaded = m_loadedFile;
    }

    std::lock_guard<std::mutex> guard( m_indiMutex );
    updateIfChanged( m_indiP_file, "current", loaded );

    return 0;
}

} // namespace app
} // namespace MagAOX

#endif // dmPlayback_hpp
