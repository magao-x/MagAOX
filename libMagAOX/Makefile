# Makefile for pre-compiling the libMagAOX header
#
-include ../local/magAOXApp.mk
include ../Make/common.mk


TARGET=

#Dependencies to trigger recompile
INCLUDEDEPS= \
	app/MagAOXApp.hpp \
	app/indiDriver.hpp \
	app/indiMacros.hpp \
	app/indiUtils.hpp \
	app/semUtils.hpp \
	app/framePoll.hpp \
	app/stateCodes.hpp \
	app/dev/semUtilsDerived.hpp \
	app/dev/outletController.hpp \
	app/dev/ioDevice.hpp \
	app/dev/stdMotionStage.hpp \
	app/dev/frameGrabber.hpp \
	app/dev/frameGrabberTiming.hpp \
	app/dev/stdCamera.hpp \
	app/dev/edtCamera.hpp \
	app/dev/dssShutter.hpp \
	app/dev/shmimMonitor.hpp \
	app/dev/dm.hpp \
	app/dev/dmTiming.hpp \
	app/dev/dmCompletion.hpp \
	app/dev/dmReaderTiming.hpp \
	app/dev/dmPipelineTiming.hpp \
	app/dev/telemeter.hpp \
	app/dev/dmPokeWFS.hpp \
	common/config.hpp \
	common/defaults.hpp \
	common/environment.hpp \
	common/dmTiming.hpp \
	common/dmCompletion.hpp \
	common/dmReaderTiming.hpp \
	common/frameGrabberTiming.hpp \
	common/spscQueue.hpp \
	common/streamCopy.hpp \
	common/timingStats.hpp \
	common/dmPipelineTiming.hpp \
	file/fileTimes.hpp \
	file/stdFileName.hpp \
	file/stdSubDir.hpp \
	ImageStreamIO/ImageStruct.hpp \
	ImageStreamIO/pixaccess.hpp \
	logger/logFileRaw.hpp \
	logger/logExtensions.hpp \
	logger/logManager.hpp \
	logger/logMap.hpp \
	logger/logMeta.hpp \
	logger/logBinarySchemata.hpp \
	logger/types/ao_operator.hpp \
	logger/types/config_log.hpp \
	logger/types/empty_log.hpp \
	logger/types/flatbuffer_log.hpp \
	logger/types/git_state.hpp \
	logger/types/indidriver_start.hpp \
	logger/types/indidriver_stop.hpp \
	logger/types/loop_closed.hpp \
	logger/types/loop_open.hpp \
	logger/types/loop_paused.hpp \
	logger/types/observer.hpp \
	logger/types/ocam_temps.hpp \
	logger/types/outlet_channel_state.hpp \
	logger/types/outlet_state.hpp \
	logger/types/pico_channel.hpp \
	logger/types/saving_start.hpp \
	logger/types/saving_state_change.hpp \
	logger/types/saving_stop.hpp \
	logger/types/software_log.hpp \
	logger/types/state_change.hpp \
	logger/types/string_log.hpp \
	logger/types/telem_outlet.hpp \
	logger/types/telem_pdu.hpp \
	logger/types/telem_ups.hpp \
	logger/types/telem_blockgains.hpp \
	logger/types/telem_chrony_stats.hpp \
	logger/types/telem_chrony_status.hpp \
	logger/types/telem_cooler.hpp \
	logger/types/telem_coreloads.hpp \
	logger/types/telem_counteroffload.hpp \
	logger/types/telem_coretemps.hpp \
	logger/types/telem_dmmodes.hpp \
	logger/types/telem_dmspeck.hpp \
	logger/types/telem_dmsynco.hpp \
	logger/types/telem_dmtimings.hpp \
	logger/types/telem_drivetemps.hpp \
	logger/types/telem_fgtimings.hpp \
	logger/types/telem_fgstage.hpp \
	logger/types/telem_fgtrace.hpp \
	logger/types/telem_po4ao.hpp \
	logger/types/telem_flowrpm.hpp \
	logger/types/telem_fxngen.hpp \
	logger/types/telem_alignloop.hpp \
	logger/types/telem_loopgain.hpp \
	logger/types/telem_modalgainopt.hpp \
	logger/types/telem_observer.hpp \
	logger/types/telem_offloading.hpp \
	logger/types/telem_pi335.hpp \
	logger/types/telem_pico.hpp \
	logger/types/telem_pokecenter.hpp \
	logger/types/telem_pokeloop.hpp \
	logger/types/telem_poltrack.hpp \
	logger/types/telem_position.hpp \
	logger/types/telem_psfacq.hpp \
	logger/types/telem_pupilfit.hpp \
	logger/types/telem_pupilfit_state.hpp \
	logger/types/telem_qwptrack.hpp \
	logger/types/telem_rhusb.hpp \
	logger/types/telem_saving_state.hpp \
	logger/types/telem_saving.hpp \
	logger/types/telem_sparkleclock.hpp \
	logger/types/telem_stage.hpp \
	logger/types/telem_stdcam.hpp \
	logger/types/telem_telcat.hpp \
	logger/types/telem_teldata.hpp \
	logger/types/telem_telenv.hpp \
	logger/types/telem_tcsi_focus.hpp \
	logger/types/telem_tcsi_labmode.hpp \
	logger/types/telem_tcsi_offload.hpp \
	logger/types/telem_tcsi_tiptilt.hpp \
	logger/types/telem_telpos.hpp \
	logger/types/telem_telsee.hpp \
	logger/types/telem_telvane.hpp \
	logger/types/telem_temps.hpp \
	logger/types/telem_usage.hpp \
	logger/types/telem_gpu.hpp \
	logger/types/telem_irq.hpp \
	logger/types/telem_raid.hpp \
	logger/types/telem_w2tcsoffloader.hpp \
	logger/types/telem_zaber.hpp \
	logger/types/text_log.hpp \
	logger/types/ttmmod_params.hpp \
	logger/types/user_log.hpp \
	sys/thSetuid.hpp \
	sys/runCommand.hpp \
	sys/boundedCommand.hpp \
	sys/cpuList.hpp \
	tty/ttyErrors.hpp \
	tty/ttyIOUtils.hpp \
	tty/ttyUSB.hpp \
	tty/usbDevice.hpp \
	tty/telnetConn.hpp \
	tty/netSerial.hpp \
	modbus/modbus.hpp \
	modbus/modbus_exception.hpp

OBJS = \
	app/MagAOXApp.o \
	app/stateCodes.o \
	app/dev/ioDevice.o \
	app/dev/outletController.o \
	app/dev/stdCamera.o \
	file/stdFileName.o \
	file/stdSubDir.o \
	logger/types/telem.o \
	logger/logFileRaw.o \
	logger/logMap.o \
	logger/logMeta.o \
	logger/logBinarySchemata.o \
	modbus/modbus.o \
	sys/runCommand.o \
	sys/boundedCommand.o \
	sys/cpuList.o \
	sys/thSetuid.o \
	tty/netSerial.o \
	tty/telnetConn.o \
	tty/ttyIOUtils.o \
	tty/ttyErrors.o \
	tty/ttyUSB.o \
	tty/usbDevice.o


all: libMagAOX.hpp.gch libMagAOX.a

# Generated types and binary schemas must be complete before parallel object compilation.
$(OBJS): logger/generated/logTypes.hpp

app/MagAOXApp.o: app/MagAOXApp.hpp app/indiDriver.hpp app/indiMacros.hpp app/indiUtils.hpp app/stateCodes.o

app/stateCodes.o: app/stateCodes.hpp

sys/boundedCommand.o: sys/boundedCommand.hpp
sys/cpuList.o: sys/cpuList.hpp

libMagAOX.hpp.gch: libMagAOX.hpp $(INCLUDEDEPS) logger/generated/logTypes.hpp $(OBJS)
../../flatlogs/bin/flatlogcodes:
	cd ../../flatlogs && make install
logger/generated/logTypes.hpp: logger/logCodes.dat logger/types/schemas/*.fbs ../flatlogs/bin/flatlogcodes
	cd logger; ../../flatlogs/bin/flatlogcodes
	cd logger/types/generated; for bfb in *.bfbs; do xxd -i $$bfb > $$(basename $$bfb).h; done
	cat logger/types/generated/*.bfbs.h > logger/generated/binarySchemata.inc

libMagAOX.a: libMagAOX.hpp.gch $(OBJS)
	ar rvs libMagAOX.a $(OBJS)

logger/logMeta.o: logger/logExtensions.hpp logger/logMap.hpp logger/logMap.cpp logger/logMeta.hpp logger/logMeta.cpp logger/generated/logTypes.hpp
logger/logMap.o: logger/logExtensions.hpp logger/logMap.hpp logger/logMap.cpp
logger/logMeta.o logger/logMap.o: logger/types/telem_dmsynco.hpp common/dmReaderTiming.hpp
logger/logMeta.o logger/logMap.o: logger/types/telem_dmtimings.hpp common/dmTiming.hpp
logger/logMeta.o: logger/types/telem_gpu.hpp logger/types/telem_irq.hpp logger/types/telem_raid.hpp
logger/logMeta.o logger/logMap.o logger/types/telem.o: logger/types/telem_ocamdelay.hpp
logger/logMeta.o logger/logMap.o logger/types/telem.o: logger/types/telem_ups.hpp
logger/logBinarySchemata.o: logger/generated/logTypes.hpp logger/generated/binarySchemata.inc

clean:
	rm -f libMagAOX.hpp.gch
	rm -f libMagAOX.a
	rm -f $(OBJS)
	rm -f *~
	rm -rf logger/generated
	rm -rf logger/types/generated

.PHONY: all clean
