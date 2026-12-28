#!/bin/sh
# preprocess.sh: MRI preprocessing for the Qiu et al. 2022 model, with two
# variants of the second skull strip (bet_B, mnimask; see mri_model/skull_strip.py).
# Derived from MRI_process/pipeline.sh of https://github.com/vkola-lab/ncomms2022
# at commit e68d9b651e4200f56b5970458be417df82167a7b (MIT licence,
# see mri_model/vendor/qiu2022/LICENSE). Changed: this header, and the step-7
# line "${FSLDIR}/bin/bet T1_MNI.nii T1_MNI_brain.nii -R -f $4 -g $5",
# replaced by the variant switch below ($6 = bet_B | mnimask). Every other line
# is the authors'. Both variants keep the authors' intensities: bet -B works on
# a bias-corrected copy, so bet_B uses only its mask (-m) and the brain image is
# T1_MNI.nii masked with it; mnimask masks bet -R's output (input intensities)
# with the dilated MNI brain mask.
# Usage: preprocess.sh <dir> <name.nii> <root> <f> <g> <variant>
#this bash script use fsl to process brain MRI into MNI template

export FSLOUTPUTTYPE='NIFTI'

echo "processing file from $1: $2"

cd $1
cp $2 $3/tmp/

cd $3/tmp/

#step1 is to swap axes so that the brain is in the same direction as MNI template.
${FSLDIR}/bin/fslreorient2std $2 T1.nii
# cp $2 T1.nii

#step2 is to estimate robust field of view
line=`${FSLDIR}/bin/robustfov -i T1.nii | grep -v Final | head -n 1`

x1=`echo ${line} | awk '{print $1}'`
x2=`echo ${line} | awk '{print $2}'`
y1=`echo ${line} | awk '{print $3}'`
y2=`echo ${line} | awk '{print $4}'`
z1=`echo ${line} | awk '{print $5}'`
z2=`echo ${line} | awk '{print $6}'`

x1=`printf "%.0f", $x1`
x2=`printf "%.0f", $x2`
y1=`printf "%.0f", $y1`
y2=`printf "%.0f", $y2`
z1=`printf "%.0f", $z1`
z2=`printf "%.0f", $z2`

#step3 is to cut the brain to get area of interest (roi), sometimes it cuts part of the brain
${FSLDIR}/bin/fslmaths T1.nii -roi $x1 $x2 $y1 $y2 $z1 $z2 0 1 T1_roi.nii
#cp T1.nii T1_roi.nii

#step4: remove skull -g 0.1 -f 0.45
${FSLDIR}/bin/bet T1_roi.nii T1_brain.nii -R

#step5: registration from cut to MNI
${FSLDIR}/bin/flirt -in T1_brain.nii -ref $FSLDIR/data/standard/MNI152_T1_1mm_brain -omat orig_to_MNI.mat
#${FSLDIR}/bin/flirt -in T1_roi.nii -ref $FSLDIR/data/standard/MNI152_T1_1mm -omat orig_to_MNI.mat

#step6: apply matrix onto original image
${FSLDIR}/bin/flirt -in T1.nii -ref $FSLDIR/data/standard/MNI152_T1_1mm_brain -applyxfm -init orig_to_MNI.mat -out T1_MNI.nii

#step7: skull remove -f 0.3 -g -0.0
case "$6" in
bet_B) ${FSLDIR}/bin/bet T1_MNI.nii T1_MNI_brain.nii -B -f $4 -g $5 -m
       ${FSLDIR}/bin/fslmaths T1_MNI.nii -mas T1_MNI_brain_mask T1_MNI_brain.nii ;;
mnimask) ${FSLDIR}/bin/bet T1_MNI.nii T1_MNI_brain.nii -R -f $4 -g $5 -m
  ${FSLDIR}/bin/fslmaths T1_MNI_brain.nii -mas ${FSLDIR}/data/standard/MNI152_T1_1mm_brain_mask_dil T1_MNI_brain.nii
  ${FSLDIR}/bin/fslmaths T1_MNI_brain_mask.nii -mas ${FSLDIR}/data/standard/MNI152_T1_1mm_brain_mask_dil T1_MNI_brain_mask.nii ;;
*) echo "unknown step-7 variant: $6"; exit 2 ;;
esac

# step8: register the skull removed scan to MNI_brain_only template again to fine tune the alignment
${FSLDIR}/bin/flirt -in T1_MNI_brain.nii -ref $FSLDIR/data/standard/MNI152_T1_1mm_brain -out T1_MNI_brain.nii

#step9: rename and move final file
mv T1_MNI_brain.nii $3/scans/$2

# clear tmp folder
rm -f $3/tmp/*
