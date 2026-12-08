/** \file upsMonitor.cpp
 * \brief Read-only UPS monitor entry point.
 */
#include "upsMonitor.hpp"

/// Run the configured UPS monitor.
int main( int argc /**< [in] command-line argument count */, char **argv /**< [in] command-line arguments */ )
{
    MagAOX::app::upsMonitor monitor;
    return monitor.main( argc, argv );
}
