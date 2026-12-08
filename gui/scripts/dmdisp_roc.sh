#!/bin/bash


if [[ $# -eq 0 ]] ; then
    echo 'must provide DM name: woofer, tweeter, or ncpc'
    exit 1
fi

DMNAME=$1
shift #removes the name from args

case ${DMNAME} in
   woofer )
      dmctrl=dmwoofer
      dmindex=00
      ;;
   tweeter )
      dmctrl=dmtweeter
      dmindex=01
      ;;
   ncpc )
      dmctrl=dmncpc
      dmindex=02
      ;;
   * )
      echo 'must provide DM name: woofer, tweeter, or ncpc'
      exit 1
esac
    
#use the rtimv config for the combine channel    
rtimvClient -c "rtimv_dm"$dmindex"disp.conf" --quality=95 &


for i in {0..11}
do
   if (($i < 10 ))
   then
      chnum="0$i"
   else
      chnum="$i"
   fi
   
   channel="dm"$dmindex"disp"$chnum
   
   echo $channel
   
   #remaining channels don't get the rtimv config
   rtimvClient  -c "rtimv_dm"$dmindex"dispXX.conf" $channel &
done




