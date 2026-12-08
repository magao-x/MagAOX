#!/bin/bash

dmdisp.sh woofer 
dmdisp.sh tweeter 
dmdisp.sh ncpc 

sleep 2

rtimvClient  -c rtimv_camacq.conf &
rtimvClient  -c rtimv_camacq_avg.conf &
rtimvClient  -c rtimv_camwfs.conf &
rtimvClient  -c rtimv_camwfs_avg.conf &
rtimvClient  camwfs_refsub_avg &
rtimvClient  -c rtimv_camtip.conf &
rtimvClient  -c rtimv_camflowfs.conf &
rtimvClient  -c rtimv_camflowfs_avg.conf &
rtimvClient  -c rtimv_camllowfs.conf &
rtimvClient  -c rtimv_camllowfs_avg.conf &
rtimvClient  -c rtimv_camsci1.conf &
rtimvClient  -c rtimv_camsci1_avg.conf &
rtimvClient  -c rtimv_camsci2.conf &
rtimvClient  -c rtimv_camsci2_avg.conf &
#rtimvClient  aol1_modevalPSDs_rawpsds &
#rtimvClient  aol1_modevalPSDs_psds &

rtimvClient  fdpr_phase &
rtimvClient  fdpr_amp &

#you must include & after any rtimvs you add
