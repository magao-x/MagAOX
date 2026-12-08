/** \file telem.cpp
 * \brief The MagAO-X logger telemetry library
 *
 * \ingroup logger_types_files
 *
 */
#include <flatlogs/flatlogs.hpp>
#include "../generated/logTypes.hpp"

namespace MagAOX
{
namespace logger
{

/// Initial last-record times for the telemetry types tracked by the recorder.
timespec telem_alignloop::lastRecord      = { 0, 0 };
timespec telem_outlet::lastRecord         = { 0, 0 };
timespec telem_pdu::lastRecord            = { 0, 0 };
timespec telem_ups::lastRecord            = { 0, 0 };
timespec cred2_temps::lastRecord          = { 0, 0 };
timespec ocam_temps::lastRecord           = { 0, 0 };
timespec telem_blockgains::lastRecord     = { 0, 0 };
timespec telem_chrony_stats::lastRecord   = { 0, 0 };
timespec telem_chrony_status::lastRecord  = { 0, 0 };
timespec telem_counteroffload::lastRecord = { 0, 0 };
timespec telem_cooler::lastRecord         = { 0, 0 };
timespec telem_coreloads::lastRecord      = { 0, 0 };
timespec telem_coretemps::lastRecord      = { 0, 0 };
timespec telem_gpu::lastRecord            = { 0, 0 };
timespec telem_irq::lastRecord            = { 0, 0 };
timespec telem_raid::lastRecord           = { 0, 0 };
timespec telem_dmmodes::lastRecord        = { 0, 0 };
timespec telem_dmspeck::lastRecord        = { 0, 0 };
timespec telem_drivetemps::lastRecord     = { 0, 0 };
timespec telem_po4ao::lastRecord          = { 0, 0 };
timespec telem_fgtimings::lastRecord      = { 0, 0 };
timespec telem_ocamdelay::lastRecord      = { 0, 0 };
timespec telem_flowrpm::lastRecord        = { 0, 0 };
timespec telem_fxngen::lastRecord         = { 0, 0 };
timespec telem_loopgain::lastRecord       = { 0, 0 };
timespec telem_modalgainopt::lastRecord   = { 0, 0 };
timespec telem_observer::lastRecord       = { 0, 0 };
timespec telem_offloading::lastRecord     = { 0, 0 };
timespec telem_w2tcsoffloader::lastRecord = { 0, 0 };
timespec telem_pi335::lastRecord          = { 0, 0 };
timespec telem_pico::lastRecord           = { 0, 0 };
timespec telem_position::lastRecord       = { 0, 0 };
timespec telem_pupilfit::lastRecord       = { 0, 0 };
timespec telem_pupilfit_state::lastRecord = { 0, 0 };
timespec telem_psfacq::lastRecord         = { 0, 0 };
timespec telem_pokecenter::lastRecord     = { 0, 0 };
timespec telem_pokeloop::lastRecord       = { 0, 0 };
timespec telem_poltrack::lastRecord       = { 0, 0 };
timespec telem_qwptrack::lastRecord       = { 0, 0 };
timespec telem_rhusb::lastRecord          = { 0, 0 };
timespec telem_saving::lastRecord         = { 0, 0 };
timespec telem_saving_state::lastRecord   = { 0, 0 };
timespec telem_sparkleclock::lastRecord   = { 0, 0 };
timespec telem_stage::lastRecord          = { 0, 0 };
timespec telem_stdcam::lastRecord         = { 0, 0 };
timespec telem_adctrack::lastRecord       = { 0, 0 };
timespec telem_qwppupil::lastRecord       = { 0, 0 };
timespec telem_telcat::lastRecord         = { 0, 0 };
timespec telem_teldata::lastRecord        = { 0, 0 };
timespec telem_tcsi_focus::lastRecord     = { 0, 0 };
timespec telem_tcsi_labmode::lastRecord   = { 0, 0 };
timespec telem_tcsi_tiptilt::lastRecord   = { 0, 0 };
timespec telem_telenv::lastRecord         = { 0, 0 };
timespec telem_telpos::lastRecord         = { 0, 0 };
timespec telem_telsee::lastRecord         = { 0, 0 };
timespec telem_telvane::lastRecord        = { 0, 0 };
timespec telem_temps::lastRecord          = { 0, 0 };
timespec telem_usage::lastRecord          = { 0, 0 };
timespec telem_zaber::lastRecord          = { 0, 0 };

} // namespace logger
} // namespace MagAOX
