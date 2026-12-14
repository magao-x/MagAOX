/** \file dmPlayback.cpp
 * \brief The MagAO-X lockstep woofer and tweeter command playback main program source file.
 *
 * \ingroup dmPlayback_files
 */

#include "dmPlayback.hpp"

int main( int argc, char **argv )
{
    MagAOX::app::dmPlayback xapp;

    return xapp.main( argc, argv );
}
