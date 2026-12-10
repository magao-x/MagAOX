/** \file app.hpp
 * \brief Shared Qt launcher, stylesheet loading, and INDI connection setup.
 */
#ifndef xqt_app_hpp
#define xqt_app_hpp

#include <QApplication>
#include <QDebug>
#include <QFile>
#include <QTextStream>

#include <mx/app/application.hpp>
#include <mx/sys/environment.hpp>
#include <mx/ioutils/fileUtils.hpp>

#include "../../../libMagAOX/common/environment.hpp"
#include "../../../libMagAOX/common/paths.hpp"

#include "xWidget.hpp"
#include "multiIndiManager.hpp"

namespace xqt
{

/// Launch a Qt widget with the GUI configuration and a shared INDI connection.
template <class widgetT>
class app : public xWidget, public mx::app::application
{
  public:
    bool m_useInvokedName{ false }; ///< Use the executable name as the device name on argument-free launches.

    std::string m_styleSheet{ ":/magaox.qss" }; ///< Qt resource or filesystem path for the application stylesheet.

    std::string m_deviceName; ///< Device name passed to the widget and used as the INDI client name.

    std::string m_ipAddress{ "127.0.0.1" }; ///< Host name or address of the INDI server.

    int m_port{ 7624 }; ///< Port of the INDI server.

    /// Set the configuration base path and keep parsed options available to the widget.
    app( bool useInvokedName = false /**< [in] Use the executable name when no arguments are supplied. */ );

    /// Resolve the GUI configuration paths and parse the application arguments.
    virtual void setup( int    argc, /**< [in] Number of command-line arguments. */
                        char **argv /**< [in] Command-line argument vector. */ );

    /// Register the launcher and widget configuration options.
    virtual void setupConfig();

    /// Read the stylesheet and INDI connection settings.
    virtual void loadConfig();

    /// Load the stylesheet, connect the widget to INDI, and run the Qt event loop.
    /** \returns The exit code from the Qt event loop.
     */
    virtual int execute();
};

template <class widgetT>
app<widgetT>::app( bool useInvokedName ) : m_useInvokedName( useInvokedName )
{
    std::string basePath = mx::sys::getEnv( MAGAOX_env_path );

    if( basePath == "" )
    {
        basePath = MAGAOX_path;
    }

    std::string configDir = mx::sys::getEnv( MAGAOX_env_config );

    if( configDir == "" )
    {
        configDir = MAGAOX_configRelPath;
    }

    m_configPathCLBase = basePath += "/" + configDir + "/";

    // Configuration files are optional.
    m_requireConfigPathGlobal = false;
    m_requireConfigPathUser   = false;
    m_requireConfigPathLocal  = false;

    m_preserveConfig = true;
}

template <class widgetT>
void app<widgetT>::setup( int argc, char **argv )
{
    m_configPathGlobal = m_configPathCLBase + "/guis.conf";

    if( argc == 1 && m_useInvokedName )
    {
        m_deviceName     = mx::ioutils::pathStem( argv[0] );
        m_configPathUser = m_configPathCLBase + "/gui_" + m_deviceName + ".conf";
    }
    else if( argc == 2 )
    {
        m_deviceName = argv[1];

        if( m_deviceName.find( ".conf" ) != std::string::npos || m_deviceName.find( '/' ) != std::string::npos )
        {
            throw std::invalid_argument(
                "Can only pass device name, not config file, as non-option argument.  Use -c <config_file> instead." );
        }

        m_configPathUser = m_configPathCLBase + "/gui_" + m_deviceName + ".conf";
    }

    application::setup( argc, argv );
}

template <class widgetT>
void app<widgetT>::setupConfig()
{
    config.add( "gui.styleSheet",
                "",
                "gui.styleSheet",
                mx::app::argType::Required,
                "gui",
                "styleSheet",
                false,
                "string",
                "Path to a Qt style sheet to replace the default." );

    config.add( "indi.device",
                "d",
                "indi.device",
                mx::app::argType::Required,
                "indi",
                "device",
                false,
                "string",
                "INDI device name." );
    config.add( "indi.ip",
                "a",
                "indi.ip",
                mx::app::argType::Required,
                "indi",
                "ip",
                false,
                "string",
                "INDI IP address or host name.  Default is 127.0.0.1." );
    config.add( "indi.port",
                "p",
                "indi.port",
                mx::app::argType::Required,
                "indi",
                "port",
                false,
                "int",
                "INDI IP port.  Default is 7624." );

    widgetT::setupConfig( config );
}

template <class widgetT>
void app<widgetT>::loadConfig()
{
    config( m_styleSheet, "gui.styleSheet" );

    config( m_deviceName, "indi.device" );
    config( m_ipAddress, "indi.ip" );
    config( m_port, "indi.port" );
}

template <class widgetT>
int app<widgetT>::execute()
{
    if( m_deviceName == "" )
    {
        throw std::invalid_argument( "No device name specified.  Either call this with a single argument specifying "
                                     "it, or use -c config_file.conf with '[indi] device='" );
    }

    QFile file( m_styleSheet.c_str() );

    if( file.open( QFile::ReadOnly | QFile::Text ) )
    {
        QTextStream stream( &file );
        qApp->setStyleSheet( stream.readAll() );
    }
    else
    {
        qWarning() << "Could not open GUI stylesheet" << file.fileName() << file.errorString();
    }

    multiIndiManager mgr( m_deviceName, m_ipAddress, m_port );
    widgetT          device( m_deviceName );

    device.loadConfig( config );
    config.clear(); // The widget has consumed its configuration.

    mgr.addSubscriber( &device );
    mgr.activate();

    device.show();
    int rv = qApp->exec();

    mgr.unsubscribe( &device );

    return rv;
}

} // namespace xqt

#endif // xqt_app_hpp
