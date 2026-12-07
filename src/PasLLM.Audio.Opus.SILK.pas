(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Audio.Opus.SILK;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// The decoder of the SILK layer of Opus (RFC 6716, section 4.2, with the updates of RFC 8251) for one stream of one
// or two channels, resampled to 48 kHz: frames of 10 and 20 ms in the narrow (8 kHz), medium (12 kHz) and wide band
// (16 kHz), alone (the SILK mode of Opus) or as the lower band of the hybrid mode, up to three frames to a packet.
//
// SILK is defined by the integer arithmetic of its reference implementation (RFC 6716, appendix A), and so it is
// computed here, operation by operation, so that the output equals that of the reference decoder sample for sample. A
// packet begins with the voice activity and low bit rate redundancy (LBRR) flags of its frames; the redundant copies
// of frames, which serve only to conceal a packet that was lost, are read past. Each frame then codes (section 4.2.7)
// its signal type and quantization offset, the gains of its subframes of 5 ms, the line spectral frequencies of its
// short-term prediction (two stages of vector quantization, stabilized, converted into a stable filter of order 10 or
// 16, interpolated in the first half of a frame of 20 ms), for a voiced frame the pitch lags with their contour over
// the subframes and the filters of five taps of the long-term prediction with its scaling, and the seed of its noise;
// and the excitation, 16 samples to a block by the shell coder with their least significant bits and signs.
//
// The synthesis (section 4.2.7.9) adds the long-term prediction to the excitation of a voiced frame (re-whitening the
// past output by the new short-term filter where it changed), filters the result by the short-term prediction and
// scales it by the gain of the subframe. A stereo stream codes mid and side, with two predictors of the side from the
// mid that are interpolated over the first 8 ms of a frame, and may leave the side out where it is inactive.
//
// The resampler to 48 kHz is that of the reference implementation (non-normative in itself, but it is what the output
// of the reference decoder is made with): an allpass-based upsampler by two followed by an interpolating FIR filter of
// eight taps at twelve fractions, behind a delay that aligns all internal rates.
//
// A frame that is lost is concealed only simply here (the last pitch period repeated and fading, silence for an
// unvoiced frame); concealment is not normative and the Opus decoder needs it only to bridge a change of mode without
// a redundant frame.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Opus.RangeCoder;

const // The longest frame at the highest internal rate (20 ms at 16 kHz), a subframe, the order of the short-term
      // prediction of the wide band, the taps of the long-term prediction
      PasLLMOpusSILKMaximumFrameLength=320;
      PasLLMOpusSILKMaximumSubframeLength=80;
      PasLLMOpusSILKMaximumLPCOrder=16;
      PasLLMOpusSILKLTPOrder=5;

type // How a frame is to be decoded: from its data, lost (concealed), or from its redundant copy
     TPasLLMOpusSILKLoss=
      (
       None,
       Lost,
       Redundancy
      );
     PPasLLMOpusSILKLoss=^TPasLLMOpusSILKLoss;

     TPasLLMOpusSILKInt16Frame=array[0..PasLLMOpusSILKMaximumFrameLength-1] of TPasLLMInt16;

     TPasLLMOpusSILKInt32Frame=array[0..PasLLMOpusSILKMaximumFrameLength-1] of TPasLLMInt32;

     TPasLLMOpusSILKOutputBuffer=array[0..(PasLLMOpusSILKMaximumFrameLength+(2*PasLLMOpusSILKMaximumSubframeLength))-1] of TPasLLMInt16;

     TPasLLMOpusSILKLPCState=array[0..PasLLMOpusSILKMaximumLPCOrder-1] of TPasLLMInt32;

     TPasLLMOpusSILKNLSF=array[0..PasLLMOpusSILKMaximumLPCOrder-1] of TPasLLMInt16;

     TPasLLMOpusSILKNLSFIndices=array[0..PasLLMOpusSILKMaximumLPCOrder] of TPasLLMInt32;

     TPasLLMOpusSILKSubframeValues=array[0..3] of TPasLLMInt32;

     TPasLLMOpusSILKFrameFlags=array[0..2] of boolean;

     TPasLLMOpusSILKResamplerDelay=array[0..47] of TPasLLMInt16;

     TPasLLMOpusSILKResamplerIIR=array[0..5] of TPasLLMInt32;

     TPasLLMOpusSILKResamplerFIR=array[0..7] of TPasLLMInt16;

     // The resampler of one channel to 48 kHz: the input held back for the delay, the states of the allpass filters
     // and of the FIR filter, the delay and rates, the input of one batch, the step of the interpolation in Q16
     TPasLLMOpusSILKResampler=record
      DelayBuffer:TPasLLMOpusSILKResamplerDelay;
      IIRState:TPasLLMOpusSILKResamplerIIR;
      FIRState:TPasLLMOpusSILKResamplerFIR;
      InputDelay:TPasLLMInt32;
      InputRate:TPasLLMInt32;
      OutputRate:TPasLLMInt32;
      BatchSize:TPasLLMInt32;
      InverseRatioQ16:TPasLLMInt32;
     end;
     PPasLLMOpusSILKResampler=^TPasLLMOpusSILKResampler;

     // The parameters of a frame as they are read from the bit stream
     TPasLLMOpusSILKIndices=record
      Gains:TPasLLMOpusSILKSubframeValues;
      LTPIndices:TPasLLMOpusSILKSubframeValues;
      NLSF:TPasLLMOpusSILKNLSFIndices;
      LagIndex:TPasLLMInt32;
      ContourIndex:TPasLLMInt32;
      SignalType:TPasLLMInt32;
      QuantizationOffsetType:TPasLLMInt32;
      NLSFInterpolationQ2:TPasLLMInt32;
      PeriodicityIndex:TPasLLMInt32;
      LTPScaleIndex:TPasLLMInt32;
      Seed:TPasLLMInt32;
     end;
     PPasLLMOpusSILKIndices=^TPasLLMOpusSILKIndices;

     // The decoder of one channel (mid or side)
     TPasLLMOpusSILKChannel=record
      // The rates and sizes: internal rate in kHz, subframes of a frame, lengths of a frame, a subframe and the
      // memory of the long-term prediction, order of the short-term prediction
      RateKHz:TPasLLMInt32;
      Subframes:TPasLLMInt32;
      FrameLength:TPasLLMInt32;
      SubframeLength:TPasLLMInt32;
      LTPMemoryLength:TPasLLMInt32;
      LPCOrder:TPasLLMInt32;
      // The state carried from frame to frame
      PreviousGainQ16:TPasLLMInt32;
      Excitation:TPasLLMOpusSILKInt32Frame;
      LPCState:TPasLLMOpusSILKLPCState;
      OutputBuffer:TPasLLMOpusSILKOutputBuffer;
      LagPrevious:TPasLLMInt32;
      LastGainIndex:TPasLLMInt32;
      PreviousNLSF:TPasLLMOpusSILKNLSF;
      FirstFrameAfterReset:boolean;
      LossCount:TPasLLMInt32;
      PreviousSignalType:TPasLLMInt32;
      CodingPreviousSignalType:TPasLLMInt32;
      CodingPreviousLagIndex:TPasLLMInt32;
      // The frames of the packet and its flags
      FramesDecoded:TPasLLMInt32;
      FramesPerPacket:TPasLLMInt32;
      VADFlags:TPasLLMOpusSILKFrameFlags;
      LBRRFlag:boolean;
      LBRRFlags:TPasLLMOpusSILKFrameFlags;
      Indices:TPasLLMOpusSILKIndices;
      Resampler:TPasLLMOpusSILKResampler;
      ResamplerReady:boolean;
     end;
     PPasLLMOpusSILKChannel=^TPasLLMOpusSILKChannel;

     TPasLLMOpusSILKChannels=array[0..1] of TPasLLMOpusSILKChannel;

     TPasLLMOpusSILKPredictors=array[0..1] of TPasLLMInt32;

     TPasLLMOpusSILKStereoMemory=array[0..1] of TPasLLMInt16;

     // The state of the stereo prediction: the predictors of the frame before, the last two samples of mid and side
     TPasLLMOpusSILKStereo=record
      PredictorsPreviousQ13:TPasLLMOpusSILKPredictors;
      Mid:TPasLLMOpusSILKStereoMemory;
      Side:TPasLLMOpusSILKStereoMemory;
     end;
     PPasLLMOpusSILKStereo=^TPasLLMOpusSILKStereo;

     TPasLLMOpusSILKStereoFrame=array[0..PasLLMOpusSILKMaximumFrameLength+1] of TPasLLMInt16;

     TPasLLMOpusSILKStereoFrames=array[0..1] of TPasLLMOpusSILKStereoFrame;

     TPasLLMOpusSILKResampled=array[0..959] of TPasLLMInt16;

     { TPasLLMOpusSILKDecoder }

     TPasLLMOpusSILKDecoder=class
      private
       // The channels put out (1 or 2), the channels coded in the stream at the last call and those the output had
       // then, whether the side was left out of the frame before
       fChannels:TPasLLMInt32;
       fChannelsInternal:TPasLLMInt32;
       fChannelsAPI:TPasLLMInt32;
       fPreviousDecodeOnlyMiddle:boolean;
       fChannelStates:TPasLLMOpusSILKChannels;
       fStereo:TPasLLMOpusSILKStereo;
       fFrames:TPasLLMOpusSILKStereoFrames;
       fResampled:TPasLLMOpusSILKResampled;
      public
       // A decoder that puts out aChannels (1 or 2) at 48 kHz
       constructor Create(const aChannels:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // Back to the state of a new decoder
       procedure Reset;
       // One frame (10 or 20 ms) of a packet of aPayloadMilliseconds (10, 20, 40 or 60) coded with aStreamChannels at
       // aInternalRate (8000, 12000 or 16000) into aOutput, interleaved by the channels put out, at full scale 1;
       // aNewPacket for the first frame of a packet. The samples put out per channel come in aSamples. False where
       // the parameters are not allowed
       function Decode(const aDecoder:TPasLLMOpusRangeDecoder;const aLoss:TPasLLMOpusSILKLoss;const aNewPacket:boolean;
                       const aPayloadMilliseconds,aStreamChannels,aInternalRate:TPasLLMInt32;const aOutput:PPasLLMDouble;
                       out aSamples:TPasLLMInt32):boolean;
      public
       property Channels:TPasLLMInt32 read fChannels;
     end;

implementation

const SILKTypeNoVoiceActivity=0;
      SILKTypeUnvoiced=1;
      SILKTypeVoiced=2;

      SILKCodeIndependently=0;
      SILKCodeIndependentlyNoLTPScaling=1;
      SILKCodeConditionally=2;

      SILKMaximumPulses=16;
      SILKShellCodecFrameLength=16;
      SILKQuantLevelAdjustQ10=80;
      SILKBWEAfterLossQ16=63570;
      SILKMaximumLPCStabilizeIterations=16;
      SILKMinimumQuantGainDB=2;
      SILKMaximumQuantGainDB=88;
      SILKQuantGainLevels=64;
      SILKMinimumDeltaGainQuant=-4;
      SILKMaximumDeltaGainQuant=36;
      SILKStereoInterpolationMilliseconds=8;
      SILKNLSFQuantMaximumAmplitude=4;
      SILKPitchMinimumLagMilliseconds=2;
      SILKPitchMaximumLagMilliseconds=18;
      SILKResamplerOrderFIR12=8;
      SILKResamplerMaximumBatchMilliseconds=10;

      // The gains: the inverse of the step of their scale in Q16 and the offset of their scale in Q7
      SILKInverseScaleQ16=(65536*(((SILKMaximumQuantGainDB-SILKMinimumQuantGainDB)*128) div 6)) div (SILKQuantGainLevels-1);
      SILKGainOffset=((SILKMinimumQuantGainDB*128) div 6)+(16*128);

      // The least inverse prediction gain of a stable filter (1/10^4 in Q30) and the largest reflection coefficient
      // (0.99975 in Q24)
      SILKMinimumInversePredictionGainQ30=107374;
      SILKReflectionLimitQ24=16773022;

type TPasLLMOpusSILKPulses=array[0..(PasLLMOpusSILKMaximumFrameLength+SILKShellCodecFrameLength)-1] of TPasLLMInt32;

     TPasLLMOpusSILKBlockValues=array[0..(((PasLLMOpusSILKMaximumFrameLength+SILKShellCodecFrameLength)-1) div SILKShellCodecFrameLength)] of TPasLLMInt32;

     TPasLLMOpusSILKLPCCoefficients=array[0..PasLLMOpusSILKMaximumLPCOrder-1] of TPasLLMInt16;

     TPasLLMOpusSILKLPCCoefficientPair=array[0..1] of TPasLLMOpusSILKLPCCoefficients;

     TPasLLMOpusSILKLTPCoefficients=array[0..(4*PasLLMOpusSILKLTPOrder)-1] of TPasLLMInt16;

     TPasLLMOpusSILKLTPTaps=array[0..PasLLMOpusSILKLTPOrder-1] of TPasLLMInt32;

     TPasLLMOpusSILKInt32LPC=array[0..PasLLMOpusSILKMaximumLPCOrder-1] of TPasLLMInt32;

     TPasLLMOpusSILKPolynomial=array[0..(PasLLMOpusSILKMaximumLPCOrder div 2)] of TPasLLMInt32;

     TPasLLMOpusSILKOrdering=array[0..15] of TPasLLMUInt8;

     TPasLLMOpusSILKLTPState=array[0..(2*PasLLMOpusSILKMaximumFrameLength)-1] of TPasLLMInt32;

     TPasLLMOpusSILKLTPInput=array[0..PasLLMOpusSILKMaximumFrameLength-1] of TPasLLMInt16;

     TPasLLMOpusSILKResidual=array[0..PasLLMOpusSILKMaximumSubframeLength-1] of TPasLLMInt32;

     TPasLLMOpusSILKSynthesisState=array[0..(PasLLMOpusSILKMaximumSubframeLength+PasLLMOpusSILKMaximumLPCOrder)-1] of TPasLLMInt32;

     TPasLLMOpusSILKResamplerBuffer=array[0..(((2*16)*SILKResamplerMaximumBatchMilliseconds)+SILKResamplerOrderFIR12)-1] of TPasLLMInt16;

     TPasLLMOpusSILKInt16Array=array[0..65535] of TPasLLMInt16;
     PPasLLMOpusSILKInt16Array=^TPasLLMOpusSILKInt16Array;

     TPasLLMOpusSILKDoubleArray=array[0..65535] of TPasLLMDouble;
     PPasLLMOpusSILKDoubleArray=^TPasLLMOpusSILKDoubleArray;

     TPasLLMOpusSILKShellBlock=array[0..15] of TPasLLMInt32;
     PPasLLMOpusSILKShellBlock=^TPasLLMOpusSILKShellBlock;

     TPasLLMOpusSILKShellLevel=array[0..7] of TPasLLMInt32;

     TPasLLMOpusSILKSignICDF=array[0..1] of TPasLLMUInt8;

     TPasLLMOpusSILKInterleaveStereo=array[0..1,0..2] of TPasLLMInt32;

     TPasLLMOpusSILKDelayMatrixRow=array[0..2] of TPasLLMInt32;

     // The parameters of a frame decoded: the pitch lags and gains of its subframes, the short-term filters of both
     // halves, the taps of the long-term prediction and its scaling
     TPasLLMOpusSILKControl=record
      PitchLags:TPasLLMOpusSILKSubframeValues;
      GainsQ16:TPasLLMOpusSILKSubframeValues;
      PredictionCoefficientsQ12:TPasLLMOpusSILKLPCCoefficientPair;
      LTPCoefficientsQ14:TPasLLMOpusSILKLTPCoefficients;
      LTPScaleQ14:TPasLLMInt32;
     end;
     PPasLLMOpusSILKControl=^TPasLLMOpusSILKControl;

// The constant tables the decoder reads from (RFC 6716, section 4.2): the inverse cumulative distributions of the
// symbols of the range decoder (iCDF, each ending with zero), the codebooks of the line spectral frequencies, of the
// filters of the long-term prediction and of the pitch contours, the levels of the stereo predictors, the cosine table
// of the conversion of the line spectral frequencies, and the filters of the resampler of the reference implementation
// (RFC 6716, section 4.2.9 and appendix A). Numbers only; what they mean and how they are read is told where they are
// used.

// The most significant bits of the first gain of a frame coded independently, per signal type
const PasLLMOpusSILKGainICDF:array[0..2,0..7] of TPasLLMUInt8=
       (
        (224,112,44,15,3,2,1,0),
        (254,237,192,132,70,23,4,0),
        (255,252,226,155,61,11,2,0)
       );

      // The change of the gain from one subframe to the next
      PasLLMOpusSILKDeltaGainICDF:array[0..40] of TPasLLMUInt8=
       (
        250,245,234,203,71,50,42,38,35,33,31,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0
       );

      // The signal type and quantization offset of an active frame
      PasLLMOpusSILKTypeOffsetVADICDF:array[0..3] of TPasLLMUInt8=(232,158,10,0);

      // The same of an inactive frame
      PasLLMOpusSILKTypeOffsetNoVADICDF:array[0..1] of TPasLLMUInt8=(230,0);

      // The redundancy flags of the frames of a packet of 40 ms
      PasLLMOpusSILKLBRRFlags2ICDF:array[0..2] of TPasLLMUInt8=(203,150,0);

      // The same of a packet of 60 ms
      PasLLMOpusSILKLBRRFlags3ICDF:array[0..6] of TPasLLMUInt8=(215,195,166,125,110,82,0);

      // A least significant bit of an excitation pulse
      PasLLMOpusSILKLSBICDF:array[0..1] of TPasLLMUInt8=(120,0);

      // The scaling of the long-term prediction
      PasLLMOpusSILKLTPScaleICDF:array[0..2] of TPasLLMUInt8=(128,64,0);

      // The interpolation of the line spectral frequencies
      PasLLMOpusSILKNLSFInterpolationFactorICDF:array[0..4] of TPasLLMUInt8=(243,221,192,181,0);

      // Uniform values of 3, 4, 5, 6 and 8
      PasLLMOpusSILKUniform3ICDF:array[0..2] of TPasLLMUInt8=(171,85,0);
      PasLLMOpusSILKUniform4ICDF:array[0..3] of TPasLLMUInt8=(192,128,64,0);
      PasLLMOpusSILKUniform5ICDF:array[0..4] of TPasLLMUInt8=(205,154,102,51,0);
      PasLLMOpusSILKUniform6ICDF:array[0..5] of TPasLLMUInt8=(213,171,128,85,43,0);
      PasLLMOpusSILKUniform8ICDF:array[0..7] of TPasLLMUInt8=(224,192,160,128,96,64,32,0);

      // The extension of a residual of the line spectral frequencies beyond +-4
      PasLLMOpusSILKNLSFExtensionICDF:array[0..6] of TPasLLMUInt8=(100,40,16,7,3,1,0);

      // The coarse parts of both stereo predictors together
      PasLLMOpusSILKStereoPredictionJointICDF:array[0..24] of TPasLLMUInt8=
       (
        249,247,246,245,244,234,210,202,201,200,197,174,82,59,56,55,54,46,22,12,11,10,9,7,0
       );

      // Whether only the mid channel is coded
      PasLLMOpusSILKStereoOnlyMidICDF:array[0..1] of TPasLLMUInt8=(64,0);

      // The levels of the stereo predictors in Q13
      PasLLMOpusSILKStereoPredictionQuantQ13:array[0..15] of TPasLLMInt16=
       (
        -13732,-10050,-8266,-7526,-6500,-5000,-2950,-820,820,2950,5000,6500,7526,8266,10050,13732
       );

      // The quantization offsets of the excitation in Q10 by signal type and offset type
      PasLLMOpusSILKQuantizationOffsetsQ10:array[0..1,0..1] of TPasLLMInt16=
       (
        (100,240),
        (32,100)
       );

      // The scalings of the long-term prediction in Q14
      PasLLMOpusSILKLTPScalesQ14:array[0..2] of TPasLLMInt16=(15565,12288,8192);

      // The periodicity index, which of the three codebooks of the filters of the long-term prediction
      PasLLMOpusSILKLTPPeriodicityICDF:array[0..2] of TPasLLMUInt8=(179,99,0);

      // The filter of the long-term prediction of a subframe in each codebook
      PasLLMOpusSILKLTPGain0ICDF:array[0..7] of TPasLLMUInt8=(71,56,43,30,21,12,6,0);
      PasLLMOpusSILKLTPGain1ICDF:array[0..15] of TPasLLMUInt8=(199,165,144,124,109,96,84,71,61,51,42,32,23,15,8,0);
      PasLLMOpusSILKLTPGain2ICDF:array[0..31] of TPasLLMUInt8=
       (
        241,225,211,199,187,175,164,153,142,132,123,114,105,96,88,80,72,64,57,50,44,38,33,29,24,20,16,12,9,5,2,0
       );

      // The codebooks of the five taps of the filters of the long-term prediction in Q7
      PasLLMOpusSILKLTPGainVQ0:array[0..7,0..4] of TPasLLMInt8=
       (
        (4,6,24,7,5),
        (0,0,2,0,0),
        (12,28,41,13,-4),
        (-9,15,42,25,14),
        (1,-2,62,41,-9),
        (-10,37,65,-4,3),
        (-6,4,66,7,-8),
        (16,14,38,-3,33)
       );
      PasLLMOpusSILKLTPGainVQ1:array[0..15,0..4] of TPasLLMInt8=
       (
        (13,22,39,23,12),
        (-1,36,64,27,-6),
        (-7,10,55,43,17),
        (1,1,8,1,1),
        (6,-11,74,53,-9),
        (-12,55,76,-12,8),
        (-3,3,93,27,-4),
        (26,39,59,3,-8),
        (2,0,77,11,9),
        (-8,22,44,-6,7),
        (40,9,26,3,9),
        (-7,20,101,-7,4),
        (3,-8,42,26,0),
        (-15,33,68,2,23),
        (-2,55,46,-2,15),
        (3,-1,21,16,41)
       );
      PasLLMOpusSILKLTPGainVQ2:array[0..31,0..4] of TPasLLMInt8=
       (
        (-6,27,61,39,5),
        (-11,42,88,4,1),
        (-2,60,65,6,-4),
        (-1,-5,73,56,1),
        (-9,19,94,29,-9),
        (0,12,99,6,4),
        (8,-19,102,46,-13),
        (3,2,13,3,2),
        (9,-21,84,72,-18),
        (-11,46,104,-22,8),
        (18,38,48,23,0),
        (-16,70,83,-21,11),
        (5,-11,117,22,-8),
        (-6,23,117,-12,3),
        (3,-8,95,28,4),
        (-10,15,77,60,-15),
        (-1,4,124,2,-4),
        (3,38,84,24,-25),
        (2,13,42,13,31),
        (21,-4,56,46,-1),
        (-1,35,79,-13,19),
        (-7,65,88,-9,-14),
        (20,4,81,49,-29),
        (20,0,75,3,-17),
        (5,-9,44,92,-8),
        (1,-3,22,69,31),
        (-6,95,41,-12,5),
        (39,67,16,-4,1),
        (0,-6,120,55,-36),
        (-13,44,122,4,-24),
        (81,5,11,3,7),
        (2,0,9,10,88)
       );

      // The first stage of the line spectral frequencies of the narrow and medium band in Q8
      PasLLMOpusSILKNLSFCodebook1NBMBQ8:array[0..31,0..9] of TPasLLMUInt8=
       (
        (12,35,60,83,108,132,157,180,206,228),
        (15,32,55,77,101,125,151,175,201,225),
        (19,42,66,89,114,137,162,184,209,230),
        (12,25,50,72,97,120,147,172,200,223),
        (26,44,69,90,114,135,159,180,205,225),
        (13,22,53,80,106,130,156,180,205,228),
        (15,25,44,64,90,115,142,168,196,222),
        (19,24,62,82,100,120,145,168,190,214),
        (22,31,50,79,103,120,151,170,203,227),
        (21,29,45,65,106,124,150,171,196,224),
        (30,49,75,97,121,142,165,186,209,229),
        (19,25,52,70,93,116,143,166,192,219),
        (26,34,62,75,97,118,145,167,194,217),
        (25,33,56,70,91,113,143,165,196,223),
        (21,34,51,72,97,117,145,171,196,222),
        (20,29,50,67,90,117,144,168,197,221),
        (22,31,48,66,95,117,146,168,196,222),
        (24,33,51,77,116,134,158,180,200,224),
        (21,28,70,87,106,124,149,170,194,217),
        (26,33,53,64,83,117,152,173,204,225),
        (27,34,65,95,108,129,155,174,210,225),
        (20,26,72,99,113,131,154,176,200,219),
        (34,43,61,78,93,114,155,177,205,229),
        (23,29,54,97,124,138,163,179,209,229),
        (30,38,56,89,118,129,158,178,200,231),
        (21,29,49,63,85,111,142,163,193,222),
        (27,48,77,103,133,158,179,196,215,232),
        (29,47,74,99,124,151,176,198,220,237),
        (33,42,61,76,93,121,155,174,207,225),
        (29,53,87,112,136,154,170,188,208,227),
        (24,30,52,84,131,150,166,186,203,229),
        (37,48,64,84,104,118,156,177,201,230)
       );

      // Its index, unvoiced and voiced
      PasLLMOpusSILKNLSFCodebook1NBMBICDF:array[0..1,0..31] of TPasLLMUInt8=
       (
        (212,178,148,129,108,96,85,82,79,77,61,59,57,56,51,49,48,45,42,41,40,38,36,34,31,30,21,12,10,3,1,0),
        (255,245,244,236,233,225,217,203,190,176,175,161,149,136,125,114,102,91,81,71,60,52,43,35,28,20,19,18,12,11,5,0)
       );

      // The tables and predictors of the second stage per vector of the first, two to a byte
      PasLLMOpusSILKNLSFCodebook2SelectNBMB:array[0..31,0..4] of TPasLLMUInt8=
       (
        (16,0,0,0,0),
        (99,66,36,36,34),
        (36,34,34,34,34),
        (83,69,36,52,34),
        (116,102,70,68,68),
        (176,102,68,68,34),
        (65,85,68,84,36),
        (116,141,152,139,170),
        (132,187,184,216,137),
        (132,249,168,185,139),
        (104,102,100,68,68),
        (178,218,185,185,170),
        (244,216,187,187,170),
        (244,187,187,219,138),
        (103,155,184,185,137),
        (116,183,155,152,136),
        (132,217,184,184,170),
        (164,217,171,155,139),
        (244,169,184,185,170),
        (164,216,223,218,138),
        (214,143,188,218,168),
        (244,141,136,155,170),
        (168,138,220,219,139),
        (164,219,202,216,137),
        (168,186,246,185,139),
        (116,185,219,185,138),
        (100,100,134,100,102),
        (34,68,68,100,68),
        (168,203,221,218,168),
        (167,154,136,104,70),
        (164,246,171,137,139),
        (137,155,218,219,139)
       );

      // The tables of the residuals of the second stage
      PasLLMOpusSILKNLSFCodebook2NBMBICDF:array[0..7,0..8] of TPasLLMUInt8=
       (
        (255,254,253,238,14,3,2,1,0),
        (255,254,252,218,35,3,2,1,0),
        (255,254,250,208,59,4,2,1,0),
        (255,254,246,194,71,10,2,1,0),
        (255,252,236,183,82,8,2,1,0),
        (255,252,235,180,90,17,2,1,0),
        (255,248,224,171,97,30,4,1,0),
        (255,254,236,173,95,37,7,1,0)
       );

      // The predictors of the residuals in Q8
      PasLLMOpusSILKNLSFPredictionNBMBQ8:array[0..17] of TPasLLMUInt8=(179,138,140,148,151,149,153,151,163,116,67,82,59,92,72,100,89,92);

      // The least distances between the line spectral frequencies in Q15
      PasLLMOpusSILKNLSFDeltaMinimumNBMBQ15:array[0..10] of TPasLLMInt16=(250,3,6,3,3,3,4,3,3,3,461);

      // The same for the wide band
      PasLLMOpusSILKNLSFCodebook1WBQ8:array[0..31,0..15] of TPasLLMUInt8=
       (
        (7,23,38,54,69,85,100,116,131,147,162,178,193,208,223,239),
        (13,25,41,55,69,83,98,112,127,142,157,171,187,203,220,236),
        (15,21,34,51,61,78,92,106,126,136,152,167,185,205,225,240),
        (10,21,36,50,63,79,95,110,126,141,157,173,189,205,221,237),
        (17,20,37,51,59,78,89,107,123,134,150,164,184,205,224,240),
        (10,15,32,51,67,81,96,112,129,142,158,173,189,204,220,236),
        (8,21,37,51,65,79,98,113,126,138,155,168,179,192,209,218),
        (12,15,34,55,63,78,87,108,118,131,148,167,185,203,219,236),
        (16,19,32,36,56,79,91,108,118,136,154,171,186,204,220,237),
        (11,28,43,58,74,89,105,120,135,150,165,180,196,211,226,241),
        (6,16,33,46,60,75,92,107,123,137,156,169,185,199,214,225),
        (11,19,30,44,57,74,89,105,121,135,152,169,186,202,218,234),
        (12,19,29,46,57,71,88,100,120,132,148,165,182,199,216,233),
        (17,23,35,46,56,77,92,106,123,134,152,167,185,204,222,237),
        (14,17,45,53,63,75,89,107,115,132,151,171,188,206,221,240),
        (9,16,29,40,56,71,88,103,119,137,154,171,189,205,222,237),
        (16,19,36,48,57,76,87,105,118,132,150,167,185,202,218,236),
        (12,17,29,54,71,81,94,104,126,136,149,164,182,201,221,237),
        (15,28,47,62,79,97,115,129,142,155,168,180,194,208,223,238),
        (8,14,30,45,62,78,94,111,127,143,159,175,192,207,223,239),
        (17,30,49,62,79,92,107,119,132,145,160,174,190,204,220,235),
        (14,19,36,45,61,76,91,108,121,138,154,172,189,205,222,238),
        (12,18,31,45,60,76,91,107,123,138,154,171,187,204,221,236),
        (13,17,31,43,53,70,83,103,114,131,149,167,185,203,220,237),
        (17,22,35,42,58,78,93,110,125,139,155,170,188,206,224,240),
        (8,15,34,50,67,83,99,115,131,146,162,178,193,209,224,239),
        (13,16,41,66,73,86,95,111,128,137,150,163,183,206,225,241),
        (17,25,37,52,63,75,92,102,119,132,144,160,175,191,212,231),
        (19,31,49,65,83,100,117,133,147,161,174,187,200,213,227,242),
        (18,31,52,68,88,103,117,126,138,149,163,177,192,207,223,239),
        (16,29,47,61,76,90,106,119,133,147,161,176,193,209,224,240),
        (15,21,35,50,61,73,86,97,110,119,129,141,175,198,218,237)
       );
      PasLLMOpusSILKNLSFCodebook1WBICDF:array[0..1,0..31] of TPasLLMUInt8=
       (
        (225,204,201,184,183,175,158,154,153,135,119,115,113,110,109,99,98,95,79,68,52,50,48,45,43,32,31,27,18,10,3,0),
        (255,251,235,230,212,201,196,182,167,166,163,151,138,124,110,104,90,78,76,70,69,57,45,34,24,21,11,6,5,4,3,0)
       );
      PasLLMOpusSILKNLSFCodebook2SelectWB:array[0..31,0..7] of TPasLLMUInt8=
       (
        (0,0,0,0,0,0,0,1),
        (100,102,102,68,68,36,34,96),
        (164,107,158,185,180,185,139,102),
        (64,66,36,34,34,0,1,32),
        (208,139,141,191,152,185,155,104),
        (96,171,104,166,102,102,102,132),
        (1,0,0,0,0,16,16,0),
        (80,109,78,107,185,139,103,101),
        (208,212,141,139,173,153,123,103),
        (36,0,0,0,0,0,0,1),
        (48,0,0,0,0,0,0,32),
        (68,135,123,119,119,103,69,98),
        (68,103,120,118,118,102,71,98),
        (134,136,157,184,182,153,139,134),
        (208,168,248,75,189,143,121,107),
        (32,49,34,34,34,0,17,2),
        (210,235,139,123,185,137,105,134),
        (98,135,104,182,100,183,171,134),
        (100,70,68,70,66,66,34,131),
        (64,166,102,68,36,2,1,0),
        (134,166,102,68,34,34,66,132),
        (212,246,158,139,107,107,87,102),
        (100,219,125,122,137,118,103,132),
        (114,135,137,105,171,106,50,34),
        (164,214,141,143,185,151,121,103),
        (192,34,0,0,0,0,0,1),
        (208,109,74,187,134,249,159,137),
        (102,110,154,118,87,101,119,101),
        (0,2,0,36,36,66,68,35),
        (96,164,102,100,36,0,2,33),
        (167,138,174,102,100,84,2,2),
        (100,107,120,119,36,197,24,0)
       );
      PasLLMOpusSILKNLSFCodebook2WBICDF:array[0..7,0..8] of TPasLLMUInt8=
       (
        (255,254,253,244,12,3,2,1,0),
        (255,254,252,224,38,3,2,1,0),
        (255,254,251,209,57,4,2,1,0),
        (255,254,244,195,69,4,2,1,0),
        (255,251,232,184,84,7,2,1,0),
        (255,254,240,186,86,14,2,1,0),
        (255,254,239,178,91,30,5,1,0),
        (255,248,227,177,100,19,2,1,0)
       );
      PasLLMOpusSILKNLSFPredictionWBQ8:array[0..29] of TPasLLMUInt8=
       (
        175,148,160,176,178,173,174,164,177,174,196,182,198,192,182,68,62,66,60,72,117,85,90,118,136,151,142,160,142,155
       );
      PasLLMOpusSILKNLSFDeltaMinimumWBQ15:array[0..16] of TPasLLMInt16=(100,3,40,3,3,3,5,14,14,10,11,3,8,9,7,3,347);

      // 2*cos(pi*n/128) in Q12, the map of the line spectral frequencies to cosines
      PasLLMOpusSILKLSFCosineQ12:array[0..128] of TPasLLMInt16=
       (
        8192,8190,8182,8170,8152,8130,8104,8072,8034,7994,7946,7896,7840,7778,7714,7644,7568,7490,7406,7318,7226,7128,7026,6922,6812,
        6698,6580,6458,6332,6204,6070,5934,5792,5648,5502,5352,5198,5040,4880,4718,4552,4382,4212,4038,3862,3684,3502,3320,3136,2948,
        2760,2570,2378,2186,1990,1794,1598,1400,1202,1002,802,602,402,202,0,-202,-402,-602,-802,-1002,-1202,-1400,-1598,-1794,-1990,
        -2186,-2378,-2570,-2760,-2948,-3136,-3320,-3502,-3684,-3862,-4038,-4212,-4382,-4552,-4718,-4880,-5040,-5198,-5352,-5502,-5648,
        -5792,-5934,-6070,-6204,-6332,-6458,-6580,-6698,-6812,-6922,-7026,-7128,-7226,-7318,-7406,-7490,-7568,-7644,-7714,-7778,-7840,
        -7896,-7946,-7994,-8034,-8072,-8104,-8130,-8152,-8170,-8182,-8190,-8192
       );

      // The count of the pulses of a block of 16 samples per rate level
      PasLLMOpusSILKPulsesPerBlockICDF:array[0..9,0..17] of TPasLLMUInt8=
       (
        (125,51,26,18,15,12,11,10,9,8,7,6,5,4,3,2,1,0),
        (198,105,45,22,15,12,11,10,9,8,7,6,5,4,3,2,1,0),
        (213,162,116,83,59,43,32,24,18,15,12,9,7,6,5,3,2,0),
        (239,187,116,59,28,16,11,10,9,8,7,6,5,4,3,2,1,0),
        (250,229,188,135,86,51,30,19,13,10,8,6,5,4,3,2,1,0),
        (249,235,213,185,156,128,103,83,66,53,42,33,26,21,17,13,10,0),
        (254,249,235,206,164,118,77,46,27,16,10,7,5,4,3,2,1,0),
        (255,253,249,239,220,191,156,119,85,57,37,23,15,10,6,4,2,0),
        (255,253,251,246,237,223,203,179,152,124,98,75,55,40,29,21,15,0),
        (255,254,253,247,220,162,106,67,42,28,18,12,9,6,4,3,2,0)
       );

      // The rate level, unvoiced and voiced
      PasLLMOpusSILKRateLevelsICDF:array[0..1,0..8] of TPasLLMUInt8=
       (
        (241,190,178,132,87,74,41,14,0),
        (223,193,157,140,106,57,39,18,0)
       );

      // The splits of the pulses of the shell coder, of 2, 4, 8 and 16 samples
      PasLLMOpusSILKShellCodeTable0:array[0..151] of TPasLLMUInt8=
       (
        128,0,214,42,0,235,128,21,0,244,184,72,11,0,248,214,128,42,7,0,248,225,170,80,25,5,0,251,236,198,126,54,18,3,0,250,238,211,159,
        82,35,15,5,0,250,231,203,168,128,88,53,25,6,0,252,238,216,185,148,108,71,40,18,4,0,253,243,225,199,166,128,90,57,31,13,3,0,254,
        246,233,212,183,147,109,73,44,23,10,2,0,255,250,240,223,198,166,128,90,58,33,16,6,1,0,255,251,244,231,210,181,146,110,75,46,25,
        12,5,1,0,255,253,248,238,221,196,164,128,92,60,35,18,8,3,1,0,255,253,249,242,229,208,180,146,110,76,48,27,14,7,3,1,0
       );
      PasLLMOpusSILKShellCodeTable1:array[0..151] of TPasLLMUInt8=
       (
        129,0,207,50,0,236,129,20,0,245,185,72,10,0,249,213,129,42,6,0,250,226,169,87,27,4,0,251,233,194,130,62,20,4,0,250,236,207,160,
        99,47,17,3,0,255,240,217,182,131,81,41,11,1,0,255,254,233,201,159,107,61,20,2,1,0,255,249,233,206,170,128,86,50,23,7,1,0,255,
        250,238,217,186,148,108,70,39,18,6,1,0,255,252,243,226,200,166,128,90,56,30,13,4,1,0,255,252,245,231,209,180,146,110,76,47,25,
        11,4,1,0,255,253,248,237,219,194,163,128,93,62,37,19,8,3,1,0,255,254,250,241,226,205,177,145,111,79,51,30,15,6,2,1,0
       );
      PasLLMOpusSILKShellCodeTable2:array[0..151] of TPasLLMUInt8=
       (
        129,0,203,54,0,234,129,23,0,245,184,73,10,0,250,215,129,41,5,0,252,232,173,86,24,3,0,253,240,200,129,56,15,2,0,253,244,217,164,
        94,38,10,1,0,253,245,226,189,132,71,27,7,1,0,253,246,231,203,159,105,56,23,6,1,0,255,248,235,213,179,133,85,47,19,5,1,0,255,254,
        243,221,194,159,117,70,37,12,2,1,0,255,254,248,234,208,171,128,85,48,22,8,2,1,0,255,254,250,240,220,189,149,107,67,36,16,6,2,1,
        0,255,254,251,243,227,201,166,128,90,55,29,13,5,2,1,0,255,254,252,246,234,213,183,147,109,73,43,22,10,4,2,1,0
       );
      PasLLMOpusSILKShellCodeTable3:array[0..151] of TPasLLMUInt8=
       (
        130,0,200,58,0,231,130,26,0,244,184,76,12,0,249,214,130,43,6,0,252,232,173,87,24,3,0,253,241,203,131,56,14,2,0,254,246,221,167,
        94,35,8,1,0,254,249,232,193,130,65,23,5,1,0,255,251,239,211,162,99,45,15,4,1,0,255,251,243,223,186,131,74,33,11,3,1,0,255,252,
        245,230,202,158,105,57,24,8,2,1,0,255,253,247,235,214,179,132,84,44,19,7,2,1,0,255,254,250,240,223,196,159,112,69,36,15,6,2,1,0,
        255,254,253,245,231,209,176,136,93,55,27,11,3,2,1,0,255,254,253,252,239,221,194,158,117,76,42,18,4,3,2,1,0
       );

      // Where the table of each count of pulses starts
      PasLLMOpusSILKShellCodeTableOffsets:array[0..16] of TPasLLMUInt8=(0,0,2,5,9,14,20,27,35,44,54,65,77,90,104,119,135);

      // The probability of a positive sign by signal type, offset type and pulses
      PasLLMOpusSILKSignICDF:array[0..41] of TPasLLMUInt8=
       (
        254,49,67,77,82,93,99,198,11,18,24,31,36,45,255,46,66,78,87,94,104,208,14,21,32,42,51,66,255,94,104,109,112,115,118,248,53,69,
        80,88,95,102
       );

      // The high part of the pitch lag
      PasLLMOpusSILKPitchLagICDF:array[0..31] of TPasLLMUInt8=
       (
        253,250,244,233,212,182,150,131,120,110,98,85,72,60,49,40,32,25,19,15,13,11,9,8,7,6,5,4,3,2,1,0
       );

      // The change of the pitch lag
      PasLLMOpusSILKPitchDeltaICDF:array[0..20] of TPasLLMUInt8=(210,208,206,203,199,193,183,168,142,104,74,52,37,27,20,14,10,6,4,2,0);

      // The contour of the pitch over the subframes: 20 ms, 20 ms narrow band, 10 ms, 10 ms narrow band
      PasLLMOpusSILKPitchContourICDF:array[0..33] of TPasLLMUInt8=
       (
        223,201,183,167,152,138,124,111,98,88,79,70,62,56,50,44,39,35,31,27,24,21,18,16,14,12,10,8,6,4,3,2,1,0
       );
      PasLLMOpusSILKPitchContourNBICDF:array[0..10] of TPasLLMUInt8=(188,176,155,138,119,97,67,43,26,10,0);
      PasLLMOpusSILKPitchContour10msICDF:array[0..11] of TPasLLMUInt8=(165,119,80,61,47,35,27,20,14,9,4,0);
      PasLLMOpusSILKPitchContour10msNBICDF:array[0..2] of TPasLLMUInt8=(113,63,0);

      // The offsets of the pitch lags of the subframes per contour
      PasLLMOpusSILKLagsStage2:array[0..3,0..10] of TPasLLMInt8=
       (
        (0,2,-1,-1,-1,0,0,1,1,0,1),
        (0,1,0,0,0,0,0,1,0,0,0),
        (0,0,1,0,0,0,1,0,0,0,0),
        (0,-1,2,1,0,1,1,0,0,-1,-1)
       );
      PasLLMOpusSILKLagsStage210ms:array[0..1,0..2] of TPasLLMInt8=
       (
        (0,1,0),
        (0,0,1)
       );
      PasLLMOpusSILKLagsStage3:array[0..3,0..33] of TPasLLMInt8=
       (
        (0,0,1,-1,0,1,-1,0,-1,1,-2,2,-2,-2,2,-3,2,3,-3,-4,3,-4,4,4,-5,5,-6,-5,6,-7,6,5,8,-9),
        (0,0,1,0,0,0,0,0,0,0,-1,1,0,0,1,-1,0,1,-1,-1,1,-1,2,1,-1,2,-2,-2,2,-2,2,2,3,-3),
        (0,1,0,0,0,0,0,0,1,0,1,0,0,1,-1,1,0,0,2,1,-1,2,-1,-1,2,-1,2,2,-1,3,-2,-2,-2,3),
        (0,1,0,0,1,0,1,-1,2,-1,2,-1,2,3,-2,3,-2,-2,4,4,-3,5,-3,-4,6,-4,6,5,-5,8,-6,-5,-7,9)
       );
      PasLLMOpusSILKLagsStage310ms:array[0..1,0..11] of TPasLLMInt8=
       (
        (0,0,1,-1,1,-1,2,-2,2,-2,3,-3),
        (0,1,0,1,-1,2,-1,2,-2,3,-2,3)
       );

      // The allpass filters of the upsampler by two, for the even and the odd samples
      PasLLMOpusSILKResamplerUp2HQ0:array[0..2] of TPasLLMInt16=(1746,14986,-26453);
      PasLLMOpusSILKResamplerUp2HQ1:array[0..2] of TPasLLMInt16=(6854,25769,-9994);

      // The interpolation filters of 8 taps at the fractions 1/24, 3/24 to 23/24, one half each
      PasLLMOpusSILKResamplerFractionalFIR12:array[0..11,0..3] of TPasLLMInt16=
       (
        (189,-600,617,30567),
        (117,-159,-1070,29704),
        (52,221,-2392,28276),
        (-4,529,-3350,26341),
        (-48,758,-3956,23973),
        (-80,905,-4235,21254),
        (-99,972,-4222,18278),
        (-107,967,-3957,15143),
        (-103,896,-3487,11950),
        (-91,773,-2865,8798),
        (-71,611,-2143,5784),
        (-46,425,-1375,2996)
       );

      // The count of the pulses of a block once ten least significant bits have been read
      PasLLMOpusSILKPulsesPerBlockShiftedICDF:array[0..16] of TPasLLMUInt8=(254,253,247,220,162,106,67,42,28,18,12,9,6,4,3,2,0);

      // The order in which the cosines enter the polynomials of the conversion of the line spectral frequencies,
      // which keeps it accurate, for the orders 16 and 10
      SILKOrdering16:TPasLLMOpusSILKOrdering=(0,15,8,7,4,11,12,3,2,13,10,5,6,9,14,1);

      SILKOrdering10:TPasLLMOpusSILKOrdering=(0,9,6,3,4,5,8,1,2,7,0,0,0,0,0,0);

      // The delays of the resampler to 48 kHz from 8, 12 and 16 kHz
      SILKResamplerDelays:TPasLLMOpusSILKDelayMatrixRow=(0,4,7);

// The integer operations of the reference implementation: the product of a 32-bit and the low 16 bits of another
// value, shifted down by 16
function SILKSMULWB(const aA,aB:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(PasLLMAudioShiftRight64(TPasLLMInt64(aA)*TPasLLMInt16(aB),16));
end;

// The same, added to aA
function SILKSMLAWB(const aA,aB,aC:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(TPasLLMInt64(aA)+SILKSMULWB(aB,aC));
end;

// The product of two 32-bit values, shifted down by 16
function SILKSMULWW(const aA,aB:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(PasLLMAudioShiftRight64(TPasLLMInt64(aA)*aB,16));
end;

// The same, added to aA
function SILKSMLAWW(const aA,aB,aC:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(TPasLLMInt64(aA)+SILKSMULWW(aB,aC));
end;

// The product of the low 16 bits of two values
function SILKSMULBB(const aA,aB:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(TPasLLMInt16(aA))*TPasLLMInt32(TPasLLMInt16(aB));
end;

// The same, added to aA
function SILKSMLABB(const aA,aB,aC:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(TPasLLMInt64(aA)+SILKSMULBB(aB,aC));
end;

// The product of two 32-bit values, shifted down by 32
function SILKSMMUL(const aA,aB:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(PasLLMAudioShiftRight64(TPasLLMInt64(aA)*aB,32));
end;

// A shift to the right with rounding
function SILKRShiftRound(const aA,aShift:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aShift=1 then begin
  result:=PasLLMAudioShiftRight32(aA,1)+(aA and 1);
 end else begin
  result:=PasLLMAudioShiftRight32(PasLLMAudioShiftRight32(aA,aShift-1)+1,1);
 end;
end;

// The same of a 64-bit value
function SILKRShiftRound64(const aA:TPasLLMInt64;const aShift:TPasLLMInt32):TPasLLMInt64; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aShift=1 then begin
  result:=PasLLMAudioShiftRight64(aA,1)+(aA and 1);
 end else begin
  result:=PasLLMAudioShiftRight64(PasLLMAudioShiftRight64(aA,aShift-1)+1,1);
 end;
end;

// A value held within 16 bits
function SILKSaturate16(const aA:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aA>32767 then begin
  result:=32767;
 end else if aA<(-32768) then begin
  result:=-32768;
 end else begin
  result:=aA;
 end;
end;

// A value held within 32 bits
function SILKSaturate32(const aA:TPasLLMInt64):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aA>High(TPasLLMInt32) then begin
  result:=High(TPasLLMInt32);
 end else if aA<Low(TPasLLMInt32) then begin
  result:=Low(TPasLLMInt32);
 end else begin
  result:=TPasLLMInt32(aA);
 end;
end;

// A shift to the left that saturates instead of overflowing
function SILKLeftShiftSaturate32(const aA,aShift:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
var Lower,Upper,Value:TPasLLMInt32;
begin
 Lower:=PasLLMAudioShiftRight32(Low(TPasLLMInt32),aShift);
 Upper:=PasLLMAudioShiftRight32(High(TPasLLMInt32),aShift);
 if aA<Lower then begin
  Value:=Lower;
 end else if aA>Upper then begin
  Value:=Upper;
 end else begin
  Value:=aA;
 end;
 result:=TPasLLMInt32(TPasLLMUInt32(Value) shl aShift);
end;

// The count of the leading zero bits of a 32-bit value
function SILKCountLeadingZeros(const aA:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aA=0 then begin
  result:=32;
 end else begin
  result:=31-PasLLMAudioHighestBit(TPasLLMUInt32(aA));
 end;
end;

// A rotation of the bits to the right, to the left for a negative count
function SILKRotateRight(const aA,aRotation:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
var Value:TPasLLMUInt32;
begin
 Value:=TPasLLMUInt32(aA);
 if aRotation=0 then begin
  result:=aA;
 end else if aRotation<0 then begin
  result:=TPasLLMInt32((Value shl (-aRotation)) or (Value shr (32+aRotation)));
 end else begin
  result:=TPasLLMInt32((Value shl (32-aRotation)) or (Value shr aRotation));
 end;
end;

// An approximation of the square root, within 2.5 % above 120
function SILKSquareRootApproximation(const aX:TPasLLMInt32):TPasLLMInt32;
var Zeros,Fraction:TPasLLMInt32;
begin
 if aX<=0 then begin
  result:=0;
  exit;
 end;
 Zeros:=SILKCountLeadingZeros(aX);
 Fraction:=SILKRotateRight(aX,24-Zeros) and $7f;
 if (Zeros and 1)<>0 then begin
  result:=32768;
 end else begin
  result:=46214;
 end;
 result:=PasLLMAudioShiftRight32(result,PasLLMAudioShiftRight32(Zeros,1));
 result:=SILKSMLAWB(result,result,SILKSMULBB(213,Fraction));
end;

// An approximation of (aA shl aQ)/aB
function SILKDivide32VariableQ(const aA,aB,aQ:TPasLLMInt32):TPasLLMInt32;
var HeadroomA,HeadroomB,Shift,Inverse,NormalA,NormalB,Value:TPasLLMInt32;
begin
 HeadroomA:=SILKCountLeadingZeros(abs(aA))-1;
 NormalA:=TPasLLMInt32(TPasLLMUInt32(aA) shl HeadroomA);
 HeadroomB:=SILKCountLeadingZeros(abs(aB))-1;
 NormalB:=TPasLLMInt32(TPasLLMUInt32(aB) shl HeadroomB);
 Inverse:=(High(TPasLLMInt32) shr 2) div PasLLMAudioShiftRight32(NormalB,16);
 Value:=SILKSMULWB(NormalA,Inverse);
 NormalA:=TPasLLMInt32(TPasLLMUInt32(NormalA)-(TPasLLMUInt32(SILKSMMUL(NormalB,Value)) shl 3));
 Value:=SILKSMLAWB(Value,NormalA,Inverse);
 Shift:=((29+HeadroomA)-HeadroomB)-aQ;
 if Shift<0 then begin
  result:=SILKLeftShiftSaturate32(Value,-Shift);
 end else if Shift<32 then begin
  result:=PasLLMAudioShiftRight32(Value,Shift);
 end else begin
  result:=0;
 end;
end;

// An approximation of (1 shl aQ)/aB
function SILKInverse32VariableQ(const aB,aQ:TPasLLMInt32):TPasLLMInt32;
var HeadroomB,Shift,Inverse,NormalB,Value,Error:TPasLLMInt32;
begin
 HeadroomB:=SILKCountLeadingZeros(abs(aB))-1;
 NormalB:=TPasLLMInt32(TPasLLMUInt32(aB) shl HeadroomB);
 Inverse:=(High(TPasLLMInt32) shr 2) div PasLLMAudioShiftRight32(NormalB,16);
 Value:=TPasLLMInt32(TPasLLMUInt32(Inverse) shl 16);
 Error:=TPasLLMInt32(TPasLLMUInt32((1 shl 29)-SILKSMULWB(NormalB,Inverse)) shl 3);
 Value:=SILKSMLAWW(Value,Error,Inverse);
 Shift:=(61-HeadroomB)-aQ;
 if Shift<=0 then begin
  result:=SILKLeftShiftSaturate32(Value,-Shift);
 end else if Shift<32 then begin
  result:=PasLLMAudioShiftRight32(Value,Shift);
 end else begin
  result:=0;
 end;
end;

// 2^(aLog/128), the inverse of the logarithm of the gains, piecewise parabolic
function SILKLog2Lin(const aLogQ7:TPasLLMInt32):TPasLLMInt32;
var Fraction:TPasLLMInt32;
begin
 if aLogQ7<0 then begin
  result:=0;
  exit;
 end;
 if aLogQ7>=3967 then begin
  result:=High(TPasLLMInt32);
  exit;
 end;
 result:=1 shl PasLLMAudioShiftRight32(aLogQ7,7);
 Fraction:=aLogQ7 and $7f;
 if aLogQ7<2048 then begin
  result:=result+PasLLMAudioShiftRight32(result*SILKSMLAWB(Fraction,SILKSMULBB(Fraction,128-Fraction),-174),7);
 end else begin
  result:=result+(PasLLMAudioShiftRight32(result,7)*SILKSMLAWB(Fraction,SILKSMULBB(Fraction,128-Fraction),-174));
 end;
end;

// The pseudo-random generator of the excitation
function SILKRandom(const aSeed:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 result:=TPasLLMInt32(TPasLLMUInt32(907633515)+(TPasLLMUInt32(aSeed)*196314165));
end;

// The resampler of a channel to 48 kHz set up for an input rate
procedure SILKResamplerInitialize(var aResampler:TPasLLMOpusSILKResampler;const aInputRate:TPasLLMInt32);
var Index,OutputRate:TPasLLMInt32;
begin
 OutputRate:=48000;
 FillChar(aResampler,SizeOf(TPasLLMOpusSILKResampler),0);
 case aInputRate of
  8000:begin
   Index:=0;
  end;
  12000:begin
   Index:=1;
  end;
  else begin
   Index:=2;
  end;
 end;
 aResampler.InputDelay:=SILKResamplerDelays[Index];
 aResampler.InputRate:=aInputRate div 1000;
 aResampler.OutputRate:=OutputRate div 1000;
 aResampler.BatchSize:=aResampler.InputRate*SILKResamplerMaximumBatchMilliseconds;

 // The step of the interpolation over the input upsampled by two, rounded up
 aResampler.InverseRatioQ16:=TPasLLMInt32(TPasLLMUInt32((aInputRate shl 15) div OutputRate) shl 2);
 while SILKSMULWW(aResampler.InverseRatioQ16,OutputRate)<(aInputRate shl 1) do begin
  inc(aResampler.InverseRatioQ16);
 end;

end;

// The input upsampled by two by two allpass sections of second order and one of first, one chain for the even and
// one for the odd samples
procedure SILKResamplerUp2HQ(var aState:TPasLLMOpusSILKResamplerIIR;const aOutput,aInput:PPasLLMOpusSILKInt16Array;const aLength:TPasLLMInt32);
var Index,Input,Output1,Output2,Difference,Correction:TPasLLMInt32;
begin
 for Index:=0 to aLength-1 do begin
  Input:=TPasLLMInt32(aInput^[Index]) shl 10;

  // The even sample
  Difference:=Input-aState[0];
  Correction:=SILKSMULWB(Difference,PasLLMOpusSILKResamplerUp2HQ0[0]);
  Output1:=aState[0]+Correction;
  aState[0]:=Input+Correction;
  Difference:=Output1-aState[1];
  Correction:=SILKSMULWB(Difference,PasLLMOpusSILKResamplerUp2HQ0[1]);
  Output2:=aState[1]+Correction;
  aState[1]:=Output1+Correction;
  Difference:=Output2-aState[2];
  Correction:=SILKSMLAWB(Difference,Difference,PasLLMOpusSILKResamplerUp2HQ0[2]);
  Output1:=aState[2]+Correction;
  aState[2]:=Output2+Correction;
  aOutput^[2*Index]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(Output1,10)));

  // The odd sample
  Difference:=Input-aState[3];
  Correction:=SILKSMULWB(Difference,PasLLMOpusSILKResamplerUp2HQ1[0]);
  Output1:=aState[3]+Correction;
  aState[3]:=Input+Correction;
  Difference:=Output1-aState[4];
  Correction:=SILKSMULWB(Difference,PasLLMOpusSILKResamplerUp2HQ1[1]);
  Output2:=aState[4]+Correction;
  aState[4]:=Output1+Correction;
  Difference:=Output2-aState[5];
  Correction:=SILKSMLAWB(Difference,Difference,PasLLMOpusSILKResamplerUp2HQ1[2]);
  Output1:=aState[5]+Correction;
  aState[5]:=Output2+Correction;
  aOutput^[(2*Index)+1]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(Output1,10)));

 end;
end;

// The upsampler by two and the interpolation by the FIR filter of eight taps, in batches of 10 ms; the samples put
// out returned
function SILKResamplerIIRFIR(var aResampler:TPasLLMOpusSILKResampler;const aOutput,aInput:PPasLLMOpusSILKInt16Array;
                             const aLength:TPasLLMInt32):TPasLLMInt32;
var Count,Remaining,MaximumIndexQ16,IndexQ16,TableIndex,Value,Offset,InputOffset:TPasLLMInt32;
    Buffer:TPasLLMOpusSILKResamplerBuffer;
    Taps:PPasLLMOpusSILKInt16Array;
begin
 result:=0;
 Move(aResampler.FIRState[0],Buffer[0],SILKResamplerOrderFIR12*SizeOf(TPasLLMInt16));
 Remaining:=aLength;
 InputOffset:=0;
 Count:=0;
 while true do begin

  // A batch upsampled behind the taps of the batch before
  Count:=Min(Remaining,aResampler.BatchSize);
  SILKResamplerUp2HQ(aResampler.IIRState,@Buffer[SILKResamplerOrderFIR12],@aInput^[InputOffset],Count);

  // The output samples interpolated from it
  MaximumIndexQ16:=Count shl 17;
  IndexQ16:=0;
  while IndexQ16<MaximumIndexQ16 do begin
   TableIndex:=SILKSMULWB(IndexQ16 and $ffff,12);
   Offset:=PasLLMAudioShiftRight32(IndexQ16,16);
   Taps:=@Buffer[Offset];
   Value:=SILKSMULBB(Taps^[0],PasLLMOpusSILKResamplerFractionalFIR12[TableIndex,0]);
   Value:=SILKSMLABB(Value,Taps^[1],PasLLMOpusSILKResamplerFractionalFIR12[TableIndex,1]);
   Value:=SILKSMLABB(Value,Taps^[2],PasLLMOpusSILKResamplerFractionalFIR12[TableIndex,2]);
   Value:=SILKSMLABB(Value,Taps^[3],PasLLMOpusSILKResamplerFractionalFIR12[TableIndex,3]);
   Value:=SILKSMLABB(Value,Taps^[4],PasLLMOpusSILKResamplerFractionalFIR12[11-TableIndex,3]);
   Value:=SILKSMLABB(Value,Taps^[5],PasLLMOpusSILKResamplerFractionalFIR12[11-TableIndex,2]);
   Value:=SILKSMLABB(Value,Taps^[6],PasLLMOpusSILKResamplerFractionalFIR12[11-TableIndex,1]);
   Value:=SILKSMLABB(Value,Taps^[7],PasLLMOpusSILKResamplerFractionalFIR12[11-TableIndex,0]);
   aOutput^[result]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(Value,15)));
   inc(result);
   inc(IndexQ16,aResampler.InverseRatioQ16);
  end;

  // On to the next batch, the last taps kept
  inc(InputOffset,Count);
  dec(Remaining,Count);
  if Remaining>0 then begin
   Move(Buffer[Count shl 1],Buffer[0],SILKResamplerOrderFIR12*SizeOf(TPasLLMInt16));
  end else begin
   break;
  end;

 end;
 Move(Buffer[Count shl 1],aResampler.FIRState[0],SILKResamplerOrderFIR12*SizeOf(TPasLLMInt16));
end;

// aLength samples (at least 1 ms) resampled to 48 kHz into aOutput: the first millisecond behind the input held back
// for the delay
procedure SILKResamplerProcess(var aResampler:TPasLLMOpusSILKResampler;const aOutput,aInput:PPasLLMOpusSILKInt16Array;const aLength:TPasLLMInt32);
var Samples:TPasLLMInt32;
begin
 Samples:=aResampler.InputRate-aResampler.InputDelay;
 Move(aInput^[0],aResampler.DelayBuffer[aResampler.InputDelay],Samples*SizeOf(TPasLLMInt16));
 SILKResamplerIIRFIR(aResampler,aOutput,@aResampler.DelayBuffer[0],aResampler.InputRate);
 SILKResamplerIIRFIR(aResampler,@aOutput^[aResampler.OutputRate],@aInput^[Samples],aLength-aResampler.InputRate);
 Move(aInput^[aLength-aResampler.InputDelay],aResampler.DelayBuffer[0],aResampler.InputDelay*SizeOf(TPasLLMInt16));
end;

// A channel back to the state of a new decoder
procedure SILKChannelInitialize(var aChannel:TPasLLMOpusSILKChannel);
begin
 FillChar(aChannel,SizeOf(TPasLLMOpusSILKChannel),0);
 aChannel.FirstFrameAfterReset:=true;
 aChannel.PreviousGainQ16:=65536;
 aChannel.Subframes:=4;
end;

// The rates, sizes and tables of a channel for an internal rate and a frame size; the state that depends on the rate
// starts anew where the rate changed
procedure SILKChannelSetRate(var aChannel:TPasLLMOpusSILKChannel;const aRateKHz:TPasLLMInt32);
var FrameLength:TPasLLMInt32;
begin
 aChannel.SubframeLength:=5*aRateKHz;
 FrameLength:=aChannel.Subframes*aChannel.SubframeLength;
 if (aChannel.RateKHz<>aRateKHz) or (not aChannel.ResamplerReady) then begin
  SILKResamplerInitialize(aChannel.Resampler,aRateKHz*1000);
  aChannel.ResamplerReady:=true;
 end;
 if (aChannel.RateKHz<>aRateKHz) or (FrameLength<>aChannel.FrameLength) then begin
  if aChannel.RateKHz<>aRateKHz then begin
   aChannel.LTPMemoryLength:=20*aRateKHz;
   if aRateKHz=16 then begin
    aChannel.LPCOrder:=16;
   end else begin
    aChannel.LPCOrder:=10;
   end;
   aChannel.FirstFrameAfterReset:=true;
   aChannel.LagPrevious:=100;
   aChannel.LastGainIndex:=10;
   aChannel.PreviousSignalType:=SILKTypeNoVoiceActivity;
   FillChar(aChannel.OutputBuffer,SizeOf(TPasLLMOpusSILKOutputBuffer),0);
   FillChar(aChannel.LPCState,SizeOf(TPasLLMOpusSILKLPCState),0);
  end;
  aChannel.RateKHz:=aRateKHz;
  aChannel.FrameLength:=FrameLength;
 end;
end;

// The parameters of a frame from the bit stream (section 4.2.7): signal type, gains, line spectral frequencies,
// pitch, long-term prediction, seed
procedure SILKDecodeIndices(var aChannel:TPasLLMOpusSILKChannel;const aDecoder:TPasLLMOpusRangeDecoder;const aFrameIndex:TPasLLMInt32;
                            const aDecodeLBRR:boolean;const aCondition:TPasLLMInt32);
var Index,Subframe,Value,Stage1,Entry,Selector,Delta:TPasLLMInt32;
    AbsoluteLag:boolean;
begin

 // The signal type and quantization offset
 if aDecodeLBRR or aChannel.VADFlags[aFrameIndex] then begin
  Value:=aDecoder.DecodeICDF(PasLLMOpusSILKTypeOffsetVADICDF,8)+2;
 end else begin
  Value:=aDecoder.DecodeICDF(PasLLMOpusSILKTypeOffsetNoVADICDF,8);
 end;
 aChannel.Indices.SignalType:=PasLLMAudioShiftRight32(Value,1);
 aChannel.Indices.QuantizationOffsetType:=Value and 1;

 // The gains: the first coded independently in two stages or conditionally, the others as deltas
 if aCondition=SILKCodeConditionally then begin
  aChannel.Indices.Gains[0]:=aDecoder.DecodeICDF(PasLLMOpusSILKDeltaGainICDF,8);
 end else begin
  aChannel.Indices.Gains[0]:=aDecoder.DecodeICDF(PasLLMOpusSILKGainICDF[aChannel.Indices.SignalType],8) shl 3;
  inc(aChannel.Indices.Gains[0],aDecoder.DecodeICDF(PasLLMOpusSILKUniform8ICDF,8));
 end;
 for Subframe:=1 to aChannel.Subframes-1 do begin
  aChannel.Indices.Gains[Subframe]:=aDecoder.DecodeICDF(PasLLMOpusSILKDeltaGainICDF,8);
 end;

 // The line spectral frequencies: the vector of the first stage, the residuals of the second
 if aChannel.LPCOrder=16 then begin
  Stage1:=aDecoder.DecodeICDF(PasLLMOpusSILKNLSFCodebook1WBICDF[PasLLMAudioShiftRight32(aChannel.Indices.SignalType,1)],8);
 end else begin
  Stage1:=aDecoder.DecodeICDF(PasLLMOpusSILKNLSFCodebook1NBMBICDF[PasLLMAudioShiftRight32(aChannel.Indices.SignalType,1)],8);
 end;
 aChannel.Indices.NLSF[0]:=Stage1;
 for Index:=0 to aChannel.LPCOrder-1 do begin
  if aChannel.LPCOrder=16 then begin
   Entry:=PasLLMOpusSILKNLSFCodebook2SelectWB[Stage1,Index shr 1];
  end else begin
   Entry:=PasLLMOpusSILKNLSFCodebook2SelectNBMB[Stage1,Index shr 1];
  end;
  if (Index and 1)=0 then begin
   Selector:=(Entry shr 1) and 7;
  end else begin
   Selector:=(Entry shr 5) and 7;
  end;
  if aChannel.LPCOrder=16 then begin
   Value:=aDecoder.DecodeICDF(PasLLMOpusSILKNLSFCodebook2WBICDF[Selector],8);
  end else begin
   Value:=aDecoder.DecodeICDF(PasLLMOpusSILKNLSFCodebook2NBMBICDF[Selector],8);
  end;
  if Value=0 then begin
   dec(Value,aDecoder.DecodeICDF(PasLLMOpusSILKNLSFExtensionICDF,8));
  end else if Value=(2*SILKNLSFQuantMaximumAmplitude) then begin
   inc(Value,aDecoder.DecodeICDF(PasLLMOpusSILKNLSFExtensionICDF,8));
  end;
  aChannel.Indices.NLSF[Index+1]:=Value-SILKNLSFQuantMaximumAmplitude;
 end;
 if aChannel.Subframes=4 then begin
  aChannel.Indices.NLSFInterpolationQ2:=aDecoder.DecodeICDF(PasLLMOpusSILKNLSFInterpolationFactorICDF,8);
 end else begin
  aChannel.Indices.NLSFInterpolationQ2:=4;
 end;

 // The pitch and the long-term prediction of a voiced frame
 if aChannel.Indices.SignalType=SILKTypeVoiced then begin
  AbsoluteLag:=true;
  if (aCondition=SILKCodeConditionally) and (aChannel.CodingPreviousSignalType=SILKTypeVoiced) then begin
   Delta:=aDecoder.DecodeICDF(PasLLMOpusSILKPitchDeltaICDF,8);
   if Delta>0 then begin
    aChannel.Indices.LagIndex:=aChannel.CodingPreviousLagIndex+(Delta-9);
    AbsoluteLag:=false;
   end;
  end;
  if AbsoluteLag then begin
   aChannel.Indices.LagIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKPitchLagICDF,8)*PasLLMAudioShiftRight32(aChannel.RateKHz,1);
   case aChannel.RateKHz of
    16:begin
     inc(aChannel.Indices.LagIndex,aDecoder.DecodeICDF(PasLLMOpusSILKUniform8ICDF,8));
    end;
    12:begin
     inc(aChannel.Indices.LagIndex,aDecoder.DecodeICDF(PasLLMOpusSILKUniform6ICDF,8));
    end;
    else begin
     inc(aChannel.Indices.LagIndex,aDecoder.DecodeICDF(PasLLMOpusSILKUniform4ICDF,8));
    end;
   end;
  end;
  aChannel.CodingPreviousLagIndex:=aChannel.Indices.LagIndex;
  if aChannel.RateKHz=8 then begin
   if aChannel.Subframes=4 then begin
    aChannel.Indices.ContourIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKPitchContourNBICDF,8);
   end else begin
    aChannel.Indices.ContourIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKPitchContour10msNBICDF,8);
   end;
  end else begin
   if aChannel.Subframes=4 then begin
    aChannel.Indices.ContourIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKPitchContourICDF,8);
   end else begin
    aChannel.Indices.ContourIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKPitchContour10msICDF,8);
   end;
  end;
  aChannel.Indices.PeriodicityIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKLTPPeriodicityICDF,8);
  for Subframe:=0 to aChannel.Subframes-1 do begin
   case aChannel.Indices.PeriodicityIndex of
    0:begin
     aChannel.Indices.LTPIndices[Subframe]:=aDecoder.DecodeICDF(PasLLMOpusSILKLTPGain0ICDF,8);
    end;
    1:begin
     aChannel.Indices.LTPIndices[Subframe]:=aDecoder.DecodeICDF(PasLLMOpusSILKLTPGain1ICDF,8);
    end;
    else begin
     aChannel.Indices.LTPIndices[Subframe]:=aDecoder.DecodeICDF(PasLLMOpusSILKLTPGain2ICDF,8);
    end;
   end;
  end;
  if aCondition=SILKCodeIndependently then begin
   aChannel.Indices.LTPScaleIndex:=aDecoder.DecodeICDF(PasLLMOpusSILKLTPScaleICDF,8);
  end else begin
   aChannel.Indices.LTPScaleIndex:=0;
  end;
 end;
 aChannel.CodingPreviousSignalType:=aChannel.Indices.SignalType;

 // The seed of the noise
 aChannel.Indices.Seed:=aDecoder.DecodeICDF(PasLLMOpusSILKUniform4ICDF,8);

end;

// The pulses of a block of 16 samples split down the binary tree of the shell coder
procedure SILKShellDecode(const aPulses:PPasLLMInt32;const aDecoder:TPasLLMOpusRangeDecoder;const aTotal:TPasLLMInt32);
var Pulses3,Pulses2,Pulses1:TPasLLMOpusSILKShellLevel;
    Output:PPasLLMOpusSILKShellBlock;

 // The pulses of a node of the tree split between its two children by the table of its level
 procedure Split(out aChild1,aChild2:TPasLLMInt32;const aParent:TPasLLMInt32;const aTable:array of TPasLLMUInt8);
 begin
  if aParent>0 then begin
   aChild1:=aDecoder.DecodeICDFAt(aTable,PasLLMOpusSILKShellCodeTableOffsets[aParent],8);
   aChild2:=aParent-aChild1;
  end else begin
   aChild1:=0;
   aChild2:=0;
  end;
 end;

begin
 Output:=PPasLLMOpusSILKShellBlock(aPulses);
 Split(Pulses3[0],Pulses3[1],aTotal,PasLLMOpusSILKShellCodeTable3);
 Split(Pulses2[0],Pulses2[1],Pulses3[0],PasLLMOpusSILKShellCodeTable2);
 Split(Pulses1[0],Pulses1[1],Pulses2[0],PasLLMOpusSILKShellCodeTable1);
 Split(Output^[0],Output^[1],Pulses1[0],PasLLMOpusSILKShellCodeTable0);
 Split(Output^[2],Output^[3],Pulses1[1],PasLLMOpusSILKShellCodeTable0);
 Split(Pulses1[2],Pulses1[3],Pulses2[1],PasLLMOpusSILKShellCodeTable1);
 Split(Output^[4],Output^[5],Pulses1[2],PasLLMOpusSILKShellCodeTable0);
 Split(Output^[6],Output^[7],Pulses1[3],PasLLMOpusSILKShellCodeTable0);
 Split(Pulses2[2],Pulses2[3],Pulses3[1],PasLLMOpusSILKShellCodeTable2);
 Split(Pulses1[4],Pulses1[5],Pulses2[2],PasLLMOpusSILKShellCodeTable1);
 Split(Output^[8],Output^[9],Pulses1[4],PasLLMOpusSILKShellCodeTable0);
 Split(Output^[10],Output^[11],Pulses1[5],PasLLMOpusSILKShellCodeTable0);
 Split(Pulses1[6],Pulses1[7],Pulses2[3],PasLLMOpusSILKShellCodeTable1);
 Split(Output^[12],Output^[13],Pulses1[6],PasLLMOpusSILKShellCodeTable0);
 Split(Output^[14],Output^[15],Pulses1[7],PasLLMOpusSILKShellCodeTable0);
end;

// The excitation of a frame (section 4.2.7.8): the rate level, the pulses of each block of 16 samples, their least
// significant bits, their signs
procedure SILKDecodePulses(const aDecoder:TPasLLMOpusRangeDecoder;var aPulses:TPasLLMOpusSILKPulses;const aSignalType,aQuantizationOffsetType,
                           aFrameLength:TPasLLMInt32);
var Index,Block,Bit,Blocks,RateLevel,Shifts,Magnitude,Base,Count,Offset:TPasLLMInt32;
    SumPulses,LeftShifts:TPasLLMOpusSILKBlockValues;
    Sign:TPasLLMOpusSILKSignICDF;
begin

 // The rate level and the count of the blocks, their counts of pulses and of least significant bits cleared
 FillChar(SumPulses,SizeOf(TPasLLMOpusSILKBlockValues),0);
 FillChar(LeftShifts,SizeOf(TPasLLMOpusSILKBlockValues),0);
 RateLevel:=aDecoder.DecodeICDF(PasLLMOpusSILKRateLevelsICDF[PasLLMAudioShiftRight32(aSignalType,1)],8);
 Blocks:=aFrameLength shr 4;
 if (Blocks*SILKShellCodecFrameLength)<aFrameLength then begin
  inc(Blocks);
 end;

 // The pulses of each block, with the escape to least significant bits
 for Block:=0 to Blocks-1 do begin
  LeftShifts[Block]:=0;
  SumPulses[Block]:=aDecoder.DecodeICDF(PasLLMOpusSILKPulsesPerBlockICDF[RateLevel],8);
  while SumPulses[Block]=(SILKMaximumPulses+1) do begin
   inc(LeftShifts[Block]);
   if LeftShifts[Block]=10 then begin
    SumPulses[Block]:=aDecoder.DecodeICDF(PasLLMOpusSILKPulsesPerBlockShiftedICDF,8);
   end else begin
    SumPulses[Block]:=aDecoder.DecodeICDF(PasLLMOpusSILKPulsesPerBlockICDF[9],8);
   end;
  end;
 end;

 // The shell decoding
 for Block:=0 to Blocks-1 do begin
  if SumPulses[Block]>0 then begin
   SILKShellDecode(@aPulses[Block*SILKShellCodecFrameLength],aDecoder,SumPulses[Block]);
  end else begin
   for Index:=0 to SILKShellCodecFrameLength-1 do begin
    aPulses[(Block*SILKShellCodecFrameLength)+Index]:=0;
   end;
  end;
 end;

 // The least significant bits
 for Block:=0 to Blocks-1 do begin
  Shifts:=LeftShifts[Block];
  if Shifts>0 then begin
   for Index:=0 to SILKShellCodecFrameLength-1 do begin
    Magnitude:=aPulses[(Block*SILKShellCodecFrameLength)+Index];
    for Bit:=0 to Shifts-1 do begin
     Magnitude:=(Magnitude shl 1)+aDecoder.DecodeICDF(PasLLMOpusSILKLSBICDF,8);
    end;
    aPulses[(Block*SILKShellCodecFrameLength)+Index]:=Magnitude;
   end;
   SumPulses[Block]:=SumPulses[Block] or (Shifts shl 5);
  end;
 end;

 // The signs
 Base:=7*(aQuantizationOffsetType+(aSignalType shl 1));
 Count:=(aFrameLength+(SILKShellCodecFrameLength div 2)) shr 4;
 Sign[1]:=0;
 for Block:=0 to Count-1 do begin
  if SumPulses[Block]>0 then begin
   Sign[0]:=PasLLMOpusSILKSignICDF[Base+Min(SumPulses[Block] and $1f,6)];
   for Index:=0 to SILKShellCodecFrameLength-1 do begin
    Offset:=(Block*SILKShellCodecFrameLength)+Index;
    if aPulses[Offset]>0 then begin
     aPulses[Offset]:=aPulses[Offset]*((aDecoder.DecodeICDF(Sign,8) shl 1)-1);
    end;
   end;
  end;
 end;

end;

// The stabilization of the line spectral frequencies (section 4.2.7.5.4): those too close moved apart until all keep
// their least distances
procedure SILKNLSFStabilize(var aNLSF:TPasLLMOpusSILKNLSF;const aDeltaMinimum:array of TPasLLMInt16;const aOrder:TPasLLMInt32);
var Loop,Index,Worst,Other:TPasLLMInt32;
    Difference,MinimumDifference,MinimumCenter,MaximumCenter,Center:TPasLLMInt32;
    Value:TPasLLMInt16;
begin

 for Loop:=0 to 19 do begin

  // The smallest distance
  MinimumDifference:=aNLSF[0]-aDeltaMinimum[0];
  Worst:=0;
  for Index:=1 to aOrder-1 do begin
   Difference:=aNLSF[Index]-(aNLSF[Index-1]+aDeltaMinimum[Index]);
   if Difference<MinimumDifference then begin
    MinimumDifference:=Difference;
    Worst:=Index;
   end;
  end;
  Difference:=32768-(aNLSF[aOrder-1]+aDeltaMinimum[aOrder]);
  if Difference<MinimumDifference then begin
   MinimumDifference:=Difference;
   Worst:=aOrder;
  end;
  if MinimumDifference>=0 then begin
   exit;
  end;

  // Moved away from the limits, or apart around their center
  if Worst=0 then begin
   aNLSF[0]:=aDeltaMinimum[0];
  end else if Worst=aOrder then begin
   aNLSF[aOrder-1]:=TPasLLMInt16(32768-aDeltaMinimum[aOrder]);
  end else begin
   MinimumCenter:=0;
   for Other:=0 to Worst-1 do begin
    inc(MinimumCenter,aDeltaMinimum[Other]);
   end;
   inc(MinimumCenter,PasLLMAudioShiftRight32(aDeltaMinimum[Worst],1));
   MaximumCenter:=32768;
   for Other:=aOrder downto Worst+1 do begin
    dec(MaximumCenter,aDeltaMinimum[Other]);
   end;
   dec(MaximumCenter,PasLLMAudioShiftRight32(aDeltaMinimum[Worst],1));
   Center:=SILKRShiftRound(TPasLLMInt32(aNLSF[Worst-1])+aNLSF[Worst],1);
   if MinimumCenter>MaximumCenter then begin
    if Center>MinimumCenter then begin
     Center:=MinimumCenter;
    end else if Center<MaximumCenter then begin
     Center:=MaximumCenter;
    end;
   end else begin
    if Center>MaximumCenter then begin
     Center:=MaximumCenter;
    end else if Center<MinimumCenter then begin
     Center:=MinimumCenter;
    end;
   end;
   aNLSF[Worst-1]:=TPasLLMInt16(Center-PasLLMAudioShiftRight32(aDeltaMinimum[Worst],1));
   aNLSF[Worst]:=TPasLLMInt16(aNLSF[Worst-1]+aDeltaMinimum[Worst]);
  end;

 end;

 // The fallback: sorted, then held to the distances from both ends
 for Index:=1 to aOrder-1 do begin
  Value:=aNLSF[Index];
  Other:=Index-1;
  while (Other>=0) and (aNLSF[Other]>Value) do begin
   aNLSF[Other+1]:=aNLSF[Other];
   dec(Other);
  end;
  aNLSF[Other+1]:=Value;
 end;
 aNLSF[0]:=TPasLLMInt16(Max(aNLSF[0],aDeltaMinimum[0]));
 for Index:=1 to aOrder-1 do begin
  aNLSF[Index]:=TPasLLMInt16(Max(TPasLLMInt32(aNLSF[Index]),SILKSaturate16(TPasLLMInt32(aNLSF[Index-1])+aDeltaMinimum[Index])));
 end;
 aNLSF[aOrder-1]:=TPasLLMInt16(Min(TPasLLMInt32(aNLSF[aOrder-1]),32768-aDeltaMinimum[aOrder]));
 for Index:=aOrder-2 downto 0 do begin
  aNLSF[Index]:=TPasLLMInt16(Min(TPasLLMInt32(aNLSF[Index]),aNLSF[Index+1]-aDeltaMinimum[Index+1]));
 end;

end;

// The line spectral frequencies in Q15 from their indices (section 4.2.7.5): the vector of the first stage, the
// residuals predicted backwards and weighted, stabilized
procedure SILKNLSFDecode(out aNLSF:TPasLLMOpusSILKNLSF;const aIndices:TPasLLMOpusSILKNLSFIndices;const aOrder:TPasLLMInt32);
var Index,Stage1,Entry,Prediction,Value,QuantStep,Previous,Next,Weight,WeightQ9:TPasLLMInt32;
    Residuals:TPasLLMOpusSILKNLSF;
    Predictors:TPasLLMOpusSILKInt32LPC;
    Codebook:TPasLLMOpusSILKInt32LPC;
begin

 // The vector of the first stage and the predictors of its residuals
 FillChar(Codebook,SizeOf(TPasLLMOpusSILKInt32LPC),0);
 FillChar(Residuals,SizeOf(TPasLLMOpusSILKNLSF),0);
 Stage1:=aIndices[0];
 for Index:=0 to aOrder-1 do begin
  if aOrder=16 then begin
   Codebook[Index]:=PasLLMOpusSILKNLSFCodebook1WBQ8[Stage1,Index];
   Entry:=PasLLMOpusSILKNLSFCodebook2SelectWB[Stage1,Index shr 1];
  end else begin
   Codebook[Index]:=PasLLMOpusSILKNLSFCodebook1NBMBQ8[Stage1,Index];
   Entry:=PasLLMOpusSILKNLSFCodebook2SelectNBMB[Stage1,Index shr 1];
  end;
  if (Index and 1)=0 then begin
   Value:=Index+((Entry and 1)*(aOrder-1));
  end else begin
   Value:=Index+(((Entry shr 4) and 1)*(aOrder-1));
  end;

  // The predictor of the last residual is never used: nothing lies above it
  if Value>=(2*(aOrder-1)) then begin
   Predictors[Index]:=0;
  end else if aOrder=16 then begin
   Predictors[Index]:=PasLLMOpusSILKNLSFPredictionWBQ8[Value];
  end else begin
   Predictors[Index]:=PasLLMOpusSILKNLSFPredictionNBMBQ8[Value];
  end;

 end;

 // The residuals, dequantized and predicted from the one above
 if aOrder=16 then begin
  QuantStep:=9830;
 end else begin
  QuantStep:=11796;
 end;
 Value:=0;
 for Index:=aOrder-1 downto 0 do begin
  Prediction:=PasLLMAudioShiftRight32(SILKSMULBB(Value,Predictors[Index]),8);
  Value:=aIndices[Index+1] shl 10;
  if Value>0 then begin
   dec(Value,102);
  end else if Value<0 then begin
   inc(Value,102);
  end;
  Value:=SILKSMLAWB(Prediction,Value,QuantStep);
  Residuals[Index]:=TPasLLMInt16(Value);
 end;

 // The residuals weighted by the inverse square roots of the weights of Laroia of the first stage
 for Index:=0 to aOrder-1 do begin
  if Index=0 then begin
   Previous:=0;
  end else begin
   Previous:=Codebook[Index-1] shl 7;
  end;
  if Index=(aOrder-1) then begin
   Next:=32768;
  end else begin
   Next:=Codebook[Index+1] shl 7;
  end;
  Weight:=((1 shl 17) div Max((Codebook[Index] shl 7)-Previous,1))+((1 shl 17) div Max(Next-(Codebook[Index] shl 7),1));
  Weight:=Min(Weight,32767);
  WeightQ9:=SILKSquareRootApproximation(Weight shl 16);
  Value:=(Codebook[Index] shl 7)+((TPasLLMInt32(Residuals[Index]) shl 14) div WeightQ9);
  if Value<0 then begin
   Value:=0;
  end else if Value>32767 then begin
   Value:=32767;
  end;
  aNLSF[Index]:=TPasLLMInt16(Value);
 end;

 // Stabilized
 if aOrder=16 then begin
  SILKNLSFStabilize(aNLSF,PasLLMOpusSILKNLSFDeltaMinimumWBQ15,aOrder);
 end else begin
  SILKNLSFStabilize(aNLSF,PasLLMOpusSILKNLSFDeltaMinimumNBMBQ15,aOrder);
 end;

end;

// A filter widened in bandwidth by the chirp factor in Q16, its coefficients of 32 bits
procedure SILKBandwidthExpander32(var aA:TPasLLMOpusSILKInt32LPC;const aOrder:TPasLLMInt32;const aChirpQ16:TPasLLMInt32);
var Index,Chirp,ChirpMinusOne:TPasLLMInt32;
begin
 Chirp:=aChirpQ16;
 ChirpMinusOne:=Chirp-65536;
 for Index:=0 to aOrder-2 do begin
  aA[Index]:=SILKSMULWW(Chirp,aA[Index]);
  inc(Chirp,SILKRShiftRound(Chirp*ChirpMinusOne,16));
 end;
 aA[aOrder-1]:=SILKSMULWW(Chirp,aA[aOrder-1]);
end;

// The same of coefficients of 16 bits
procedure SILKBandwidthExpander(var aA:TPasLLMOpusSILKLPCCoefficients;const aOrder:TPasLLMInt32;const aChirpQ16:TPasLLMInt32);
var Index,Chirp,ChirpMinusOne:TPasLLMInt32;
begin
 Chirp:=aChirpQ16;
 ChirpMinusOne:=Chirp-65536;
 for Index:=0 to aOrder-2 do begin
  aA[Index]:=TPasLLMInt16(SILKRShiftRound(Chirp*aA[Index],16));
  inc(Chirp,SILKRShiftRound(Chirp*ChirpMinusOne,16));
 end;
 aA[aOrder-1]:=TPasLLMInt16(SILKRShiftRound(Chirp*aA[aOrder-1],16));
end;

// The inverse of the prediction gain of a filter in Q30, zero where it is not stable (section 4.2.7.5.8), by the
// reflection coefficients of the recursion of Levinson run backwards
function SILKLPCInversePredictionGain(const aA:TPasLLMOpusSILKLPCCoefficients;const aOrder:TPasLLMInt32):TPasLLMInt32;
var Index,Inner,MultiplierQ,DCResponse:TPasLLMInt32;
    InverseGainQ30,ReflectionQ31,Multiplier1Q30,Multiplier2,Value1,Value2:TPasLLMInt32;
    Product:TPasLLMInt64;
    CoefficientsQ24:TPasLLMOpusSILKInt32LPC;
begin

 // The coefficients in Q24; a filter whose response at DC reaches one is not stable
 result:=0;
 DCResponse:=0;
 FillChar(CoefficientsQ24,SizeOf(TPasLLMOpusSILKInt32LPC),0);
 for Index:=0 to aOrder-1 do begin
  inc(DCResponse,aA[Index]);
  CoefficientsQ24[Index]:=TPasLLMInt32(aA[Index]) shl 12;
 end;
 if DCResponse>=4096 then begin
  exit;
 end;

 // The orders from the highest down, each reflection coefficient taken off the filter
 InverseGainQ30:=1 shl 30;
 for Index:=aOrder-1 downto 1 do begin
  if (CoefficientsQ24[Index]>SILKReflectionLimitQ24) or (CoefficientsQ24[Index]<(-SILKReflectionLimitQ24)) then begin
   exit;
  end;
  ReflectionQ31:=-TPasLLMInt32(TPasLLMUInt32(CoefficientsQ24[Index]) shl 7);
  Multiplier1Q30:=(1 shl 30)-SILKSMMUL(ReflectionQ31,ReflectionQ31);
  InverseGainQ30:=TPasLLMInt32(TPasLLMUInt32(SILKSMMUL(InverseGainQ30,Multiplier1Q30)) shl 2);
  if InverseGainQ30<SILKMinimumInversePredictionGainQ30 then begin
   exit;
  end;
  MultiplierQ:=32-SILKCountLeadingZeros(abs(Multiplier1Q30));
  Multiplier2:=SILKInverse32VariableQ(Multiplier1Q30,MultiplierQ+30);
  for Inner:=0 to ((Index+1) shr 1)-1 do begin
   Value1:=CoefficientsQ24[Inner];
   Value2:=CoefficientsQ24[(Index-Inner)-1];
   Product:=SILKRShiftRound64(TPasLLMInt64(SILKSaturate32(TPasLLMInt64(Value1)-TPasLLMInt32(SILKRShiftRound64(TPasLLMInt64(Value2)*ReflectionQ31,31))))*Multiplier2,
                              MultiplierQ);
   if (Product>High(TPasLLMInt32)) or (Product<Low(TPasLLMInt32)) then begin
    exit;
   end;
   CoefficientsQ24[Inner]:=TPasLLMInt32(Product);
   Product:=SILKRShiftRound64(TPasLLMInt64(SILKSaturate32(TPasLLMInt64(Value2)-TPasLLMInt32(SILKRShiftRound64(TPasLLMInt64(Value1)*ReflectionQ31,31))))*Multiplier2,
                              MultiplierQ);
   if (Product>High(TPasLLMInt32)) or (Product<Low(TPasLLMInt32)) then begin
    exit;
   end;
   CoefficientsQ24[(Index-Inner)-1]:=TPasLLMInt32(Product);
  end;
 end;

 // The last reflection coefficient
 if (CoefficientsQ24[0]>SILKReflectionLimitQ24) or (CoefficientsQ24[0]<(-SILKReflectionLimitQ24)) then begin
  exit;
 end;
 ReflectionQ31:=-TPasLLMInt32(TPasLLMUInt32(CoefficientsQ24[0]) shl 7);
 Multiplier1Q30:=(1 shl 30)-SILKSMMUL(ReflectionQ31,ReflectionQ31);
 InverseGainQ30:=TPasLLMInt32(TPasLLMUInt32(SILKSMMUL(InverseGainQ30,Multiplier1Q30)) shl 2);
 if InverseGainQ30<SILKMinimumInversePredictionGainQ30 then begin
  exit;
 end;
 result:=InverseGainQ30;

end;

// The polynomial of the cosines aStart, aStart+2, ... of the line spectral frequencies in Q16
procedure SILKNLSF2AFindPolynomial(out aOutput:TPasLLMOpusSILKPolynomial;const aCosines:TPasLLMOpusSILKInt32LPC;const aStart,aHalfOrder:TPasLLMInt32);
var Outer,Inner,Value:TPasLLMInt32;
begin
 aOutput[0]:=1 shl 16;
 aOutput[1]:=-aCosines[aStart];
 for Outer:=1 to aHalfOrder-1 do begin
  Value:=aCosines[(2*Outer)+aStart];
  aOutput[Outer+1]:=TPasLLMInt32((aOutput[Outer-1] shl 1)-TPasLLMInt32(SILKRShiftRound64(TPasLLMInt64(Value)*aOutput[Outer],16)));
  for Inner:=Outer downto 2 do begin
   aOutput[Inner]:=TPasLLMInt32(aOutput[Inner]+(aOutput[Inner-2]-TPasLLMInt32(SILKRShiftRound64(TPasLLMInt64(Value)*aOutput[Inner-1],16))));
  end;
  aOutput[1]:=aOutput[1]-Value;
 end;
end;

// The filter of the short-term prediction in Q12 from the line spectral frequencies (section 4.2.7.5.6): the
// polynomials of the even and the odd ones, the coefficients fitted into 16 bits and widened until the filter is
// stable
procedure SILKNLSF2A(out aA:TPasLLMOpusSILKLPCCoefficients;const aNLSF:TPasLLMOpusSILKNLSF;const aOrder:TPasLLMInt32);
var Index,Iteration,HalfOrder,IntegerPart,Fraction,Cosine,Delta,MaximumAbsolute,AbsoluteValue,Worst,Chirp:TPasLLMInt32;
    Cosines,CoefficientsQ17:TPasLLMOpusSILKInt32LPC;
    PolynomialP,PolynomialQ:TPasLLMOpusSILKPolynomial;
    Ordering:TPasLLMOpusSILKOrdering;
begin

 // The order in which the cosines enter the polynomials, the filter and its work cleared
 FillChar(aA,SizeOf(TPasLLMOpusSILKLPCCoefficients),0);
 FillChar(Cosines,SizeOf(TPasLLMOpusSILKInt32LPC),0);
 FillChar(CoefficientsQ17,SizeOf(TPasLLMOpusSILKInt32LPC),0);
 if aOrder=16 then begin
  Ordering:=SILKOrdering16;
 end else begin
  Ordering:=SILKOrdering10;
 end;

 // The cosines by linear interpolation of the table, in Q16
 for Index:=0 to aOrder-1 do begin
  IntegerPart:=PasLLMAudioShiftRight32(aNLSF[Index],8);
  Fraction:=aNLSF[Index]-(IntegerPart shl 8);
  Cosine:=PasLLMOpusSILKLSFCosineQ12[IntegerPart];
  Delta:=PasLLMOpusSILKLSFCosineQ12[IntegerPart+1]-Cosine;
  Cosines[Ordering[Index]]:=SILKRShiftRound((Cosine shl 8)+(Delta*Fraction),4);
 end;

 // The polynomials and from them the coefficients in Q17
 HalfOrder:=aOrder shr 1;
 SILKNLSF2AFindPolynomial(PolynomialP,Cosines,0,HalfOrder);
 SILKNLSF2AFindPolynomial(PolynomialQ,Cosines,1,HalfOrder);
 for Index:=0 to HalfOrder-1 do begin
  CoefficientsQ17[Index]:=TPasLLMInt32((-(PolynomialQ[Index+1]-PolynomialQ[Index]))-(PolynomialP[Index+1]+PolynomialP[Index]));
  CoefficientsQ17[(aOrder-Index)-1]:=TPasLLMInt32((PolynomialQ[Index+1]-PolynomialQ[Index])-(PolynomialP[Index+1]+PolynomialP[Index]));
 end;

 // The largest coefficient brought into 16 bits by bandwidth expansion, ten times at most, then clipped
 Iteration:=0;
 Worst:=0;
 while Iteration<10 do begin
  MaximumAbsolute:=0;
  for Index:=0 to aOrder-1 do begin
   AbsoluteValue:=abs(CoefficientsQ17[Index]);
   if AbsoluteValue>MaximumAbsolute then begin
    MaximumAbsolute:=AbsoluteValue;
    Worst:=Index;
   end;
  end;
  MaximumAbsolute:=SILKRShiftRound(MaximumAbsolute,5);
  if MaximumAbsolute>32767 then begin
   MaximumAbsolute:=Min(MaximumAbsolute,163838);
   Chirp:=65470-(((MaximumAbsolute-32767) shl 14) div PasLLMAudioShiftRight32(MaximumAbsolute*(Worst+1),2));
   SILKBandwidthExpander32(CoefficientsQ17,aOrder,Chirp);
  end else begin
   break;
  end;
  inc(Iteration);
 end;
 if Iteration=10 then begin
  for Index:=0 to aOrder-1 do begin
   aA[Index]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(CoefficientsQ17[Index],5)));
   CoefficientsQ17[Index]:=TPasLLMInt32(aA[Index]) shl 5;
  end;
 end else begin
  for Index:=0 to aOrder-1 do begin
   aA[Index]:=TPasLLMInt16(SILKRShiftRound(CoefficientsQ17[Index],5));
  end;
 end;

 // Widened further until stable
 for Iteration:=0 to SILKMaximumLPCStabilizeIterations-1 do begin
  if SILKLPCInversePredictionGain(aA,aOrder)=0 then begin
   SILKBandwidthExpander32(CoefficientsQ17,aOrder,65536-(2 shl Iteration));
   for Index:=0 to aOrder-1 do begin
    aA[Index]:=TPasLLMInt16(SILKRShiftRound(CoefficientsQ17[Index],5));
   end;
  end else begin
   break;
  end;
 end;

end;

// The gains of the subframes in Q16 from their indices (section 4.2.7.4)
procedure SILKGainsDequantize(var aControl:TPasLLMOpusSILKControl;var aChannel:TPasLLMOpusSILKChannel;const aConditional:boolean);
var Subframe,Value,Threshold,Previous:TPasLLMInt32;
begin
 Previous:=aChannel.LastGainIndex;
 for Subframe:=0 to aChannel.Subframes-1 do begin
  if (Subframe=0) and (not aConditional) then begin
   Previous:=Max(aChannel.Indices.Gains[Subframe],Previous-16);
  end else begin
   Value:=aChannel.Indices.Gains[Subframe]+SILKMinimumDeltaGainQuant;
   Threshold:=((2*SILKMaximumDeltaGainQuant)-SILKQuantGainLevels)+Previous;
   if Value>Threshold then begin
    inc(Previous,(Value shl 1)-Threshold);
   end else begin
    inc(Previous,Value);
   end;
  end;
  Previous:=Min(Max(Previous,0),SILKQuantGainLevels-1);
  aControl.GainsQ16[Subframe]:=SILKLog2Lin(Min(SILKSMULWB(SILKInverseScaleQ16,Previous)+SILKGainOffset,3967));
 end;
 aChannel.LastGainIndex:=Previous;
end;

// The parameters of a frame from its indices (section 4.2.7): gains, filters, pitch lags, long-term prediction
procedure SILKDecodeParameters(var aChannel:TPasLLMOpusSILKChannel;out aControl:TPasLLMOpusSILKControl;const aCondition:TPasLLMInt32);
var Index,Subframe,LagMinimum,LagMaximum,Lag,Offset,Entry:TPasLLMInt32;
    NLSF,NLSF0:TPasLLMOpusSILKNLSF;
begin

 // The gains
 FillChar(aControl,SizeOf(TPasLLMOpusSILKControl),0);
 SILKGainsDequantize(aControl,aChannel,aCondition=SILKCodeConditionally);

 // The short-term filters of the second half and, interpolated where asked, of the first
 SILKNLSFDecode(NLSF,aChannel.Indices.NLSF,aChannel.LPCOrder);
 SILKNLSF2A(aControl.PredictionCoefficientsQ12[1],NLSF,aChannel.LPCOrder);
 if aChannel.FirstFrameAfterReset then begin
  aChannel.Indices.NLSFInterpolationQ2:=4;
 end;
 if aChannel.Indices.NLSFInterpolationQ2<4 then begin
  FillChar(NLSF0,SizeOf(TPasLLMOpusSILKNLSF),0);
  for Index:=0 to aChannel.LPCOrder-1 do begin
   NLSF0[Index]:=TPasLLMInt16(aChannel.PreviousNLSF[Index]+
                              PasLLMAudioShiftRight32(aChannel.Indices.NLSFInterpolationQ2*(TPasLLMInt32(NLSF[Index])-aChannel.PreviousNLSF[Index]),2));
  end;
  SILKNLSF2A(aControl.PredictionCoefficientsQ12[0],NLSF0,aChannel.LPCOrder);
 end else begin
  aControl.PredictionCoefficientsQ12[0]:=aControl.PredictionCoefficientsQ12[1];
 end;
 aChannel.PreviousNLSF:=NLSF;
 if aChannel.LossCount>0 then begin
  SILKBandwidthExpander(aControl.PredictionCoefficientsQ12[0],aChannel.LPCOrder,SILKBWEAfterLossQ16);
  SILKBandwidthExpander(aControl.PredictionCoefficientsQ12[1],aChannel.LPCOrder,SILKBWEAfterLossQ16);
 end;

 // The pitch lags and the long-term prediction of a voiced frame
 if aChannel.Indices.SignalType=SILKTypeVoiced then begin
  LagMinimum:=SILKPitchMinimumLagMilliseconds*aChannel.RateKHz;
  LagMaximum:=SILKPitchMaximumLagMilliseconds*aChannel.RateKHz;
  Lag:=LagMinimum+aChannel.Indices.LagIndex;
  for Subframe:=0 to aChannel.Subframes-1 do begin
   if aChannel.RateKHz=8 then begin
    if aChannel.Subframes=4 then begin
     Offset:=PasLLMOpusSILKLagsStage2[Subframe,aChannel.Indices.ContourIndex];
    end else begin
     Offset:=PasLLMOpusSILKLagsStage210ms[Subframe,aChannel.Indices.ContourIndex];
    end;
   end else begin
    if aChannel.Subframes=4 then begin
     Offset:=PasLLMOpusSILKLagsStage3[Subframe,aChannel.Indices.ContourIndex];
    end else begin
     Offset:=PasLLMOpusSILKLagsStage310ms[Subframe,aChannel.Indices.ContourIndex];
    end;
   end;
   aControl.PitchLags[Subframe]:=Min(Max(Lag+Offset,LagMinimum),LagMaximum);
  end;
  for Subframe:=0 to aChannel.Subframes-1 do begin
   Entry:=aChannel.Indices.LTPIndices[Subframe];
   for Index:=0 to PasLLMOpusSILKLTPOrder-1 do begin
    case aChannel.Indices.PeriodicityIndex of
     0:begin
      aControl.LTPCoefficientsQ14[(Subframe*PasLLMOpusSILKLTPOrder)+Index]:=TPasLLMInt16(PasLLMOpusSILKLTPGainVQ0[Entry,Index]) shl 7;
     end;
     1:begin
      aControl.LTPCoefficientsQ14[(Subframe*PasLLMOpusSILKLTPOrder)+Index]:=TPasLLMInt16(PasLLMOpusSILKLTPGainVQ1[Entry,Index]) shl 7;
     end;
     else begin
      aControl.LTPCoefficientsQ14[(Subframe*PasLLMOpusSILKLTPOrder)+Index]:=TPasLLMInt16(PasLLMOpusSILKLTPGainVQ2[Entry,Index]) shl 7;
     end;
    end;
   end;
  end;
  aControl.LTPScaleQ14:=PasLLMOpusSILKLTPScalesQ14[aChannel.Indices.LTPScaleIndex];
 end else begin
  aChannel.Indices.PeriodicityIndex:=0;
  aControl.LTPScaleQ14:=0;
 end;

end;

// The analysis filter of the short-term prediction of aLength samples, the first aOrder of the output zero
procedure SILKLPCAnalysisFilter(const aOutput,aInput:PPasLLMOpusSILKInt16Array;const aCoefficients:TPasLLMOpusSILKLPCCoefficients;
                                const aLength,aOrder:TPasLLMInt32);
var Index,Tap,Value:TPasLLMInt32;
begin
 for Index:=aOrder to aLength-1 do begin
  Value:=0;
  for Tap:=0 to aOrder-1 do begin
   Value:=TPasLLMInt32(TPasLLMUInt32(Value)+TPasLLMUInt32(SILKSMULBB(aInput^[(Index-1)-Tap],aCoefficients[Tap])));
  end;
  Value:=TPasLLMInt32(TPasLLMUInt32(TPasLLMInt32(aInput^[Index]) shl 12)-TPasLLMUInt32(Value));
  aOutput^[Index]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(Value,12)));
 end;
 for Index:=0 to aOrder-1 do begin
  aOutput^[Index]:=0;
 end;
end;

// The synthesis of a frame (section 4.2.7.9): the excitation, the long-term prediction of a voiced frame, the
// short-term prediction, the gains
procedure SILKDecodeCore(var aChannel:TPasLLMOpusSILKChannel;var aControl:TPasLLMOpusSILKControl;const aOutput:PPasLLMOpusSILKInt16Array;
                         const aPulses:TPasLLMOpusSILKPulses);
var Index,Subframe,Tap,Lag,StartIndex,LTPBufferIndex,SignalType,OffsetQ10,Seed,GainQ10,InverseGainQ31,GainAdjustmentQ16,
    LTPPredictionQ13,LPCPredictionQ10,Value,Base:TPasLLMInt32;
    Interpolation:boolean;
    LTPInput:TPasLLMOpusSILKLTPInput;
    LTPState:TPasLLMOpusSILKLTPState;
    Residual:TPasLLMOpusSILKResidual;
    State:TPasLLMOpusSILKSynthesisState;
    CoefficientsQ12:TPasLLMOpusSILKLPCCoefficients;
    TapsQ14:TPasLLMOpusSILKLTPTaps;
    Output:PPasLLMOpusSILKInt16Array;
begin

 OffsetQ10:=PasLLMOpusSILKQuantizationOffsetsQ10[PasLLMAudioShiftRight32(aChannel.Indices.SignalType,1),aChannel.Indices.QuantizationOffsetType];
 Interpolation:=aChannel.Indices.NLSFInterpolationQ2<4;

 // The excitation: the pulses less the adjustment of their level plus the offset, signs from the seed
 Seed:=aChannel.Indices.Seed;
 for Index:=0 to aChannel.FrameLength-1 do begin
  Seed:=SILKRandom(Seed);
  Value:=aPulses[Index] shl 14;
  if Value>0 then begin
   dec(Value,SILKQuantLevelAdjustQ10 shl 4);
  end else if Value<0 then begin
   inc(Value,SILKQuantLevelAdjustQ10 shl 4);
  end;
  inc(Value,OffsetQ10 shl 4);
  if Seed<0 then begin
   Value:=-Value;
  end;
  aChannel.Excitation[Index]:=Value;
  Seed:=TPasLLMInt32(TPasLLMUInt32(Seed)+TPasLLMUInt32(aPulses[Index]));
 end;

 // The subframes, their state of the long-term prediction and their residual cleared
 FillChar(LTPState,SizeOf(TPasLLMOpusSILKLTPState),0);
 FillChar(Residual,SizeOf(TPasLLMOpusSILKResidual),0);
 Move(aChannel.LPCState[0],State[0],PasLLMOpusSILKMaximumLPCOrder*SizeOf(TPasLLMInt32));
 LTPBufferIndex:=aChannel.LTPMemoryLength;
 Lag:=0;
 for Subframe:=0 to aChannel.Subframes-1 do begin

  CoefficientsQ12:=aControl.PredictionCoefficientsQ12[Subframe shr 1];
  for Tap:=0 to PasLLMOpusSILKLTPOrder-1 do begin
   TapsQ14[Tap]:=aControl.LTPCoefficientsQ14[(Subframe*PasLLMOpusSILKLTPOrder)+Tap];
  end;
  SignalType:=aChannel.Indices.SignalType;
  GainQ10:=PasLLMAudioShiftRight32(aControl.GainsQ16[Subframe],6);
  InverseGainQ31:=SILKInverse32VariableQ(aControl.GainsQ16[Subframe],47);

  // The state of the short-term prediction scaled where the gain changed
  if aControl.GainsQ16[Subframe]<>aChannel.PreviousGainQ16 then begin
   GainAdjustmentQ16:=SILKDivide32VariableQ(aChannel.PreviousGainQ16,aControl.GainsQ16[Subframe],16);
   for Index:=0 to PasLLMOpusSILKMaximumLPCOrder-1 do begin
    State[Index]:=SILKSMULWW(GainAdjustmentQ16,State[Index]);
   end;
  end else begin
   GainAdjustmentQ16:=1 shl 16;
  end;
  aChannel.PreviousGainQ16:=aControl.GainsQ16[Subframe];

  // No abrupt change from a concealed voiced frame to an unvoiced one
  if (((aChannel.LossCount>0) and (aChannel.PreviousSignalType=SILKTypeVoiced)) and (aChannel.Indices.SignalType<>SILKTypeVoiced)) and
     (Subframe<2) then begin
   for Tap:=0 to PasLLMOpusSILKLTPOrder-1 do begin
    TapsQ14[Tap]:=0;
   end;
   TapsQ14[PasLLMOpusSILKLTPOrder div 2]:=4096;
   SignalType:=SILKTypeVoiced;
   aControl.PitchLags[Subframe]:=aChannel.LagPrevious;
  end;

  if SignalType=SILKTypeVoiced then begin
   Lag:=aControl.PitchLags[Subframe];

   // The past output whitened anew by the filter of this half, or the state of the long-term prediction rescaled
   // where the gain changed
   if (Subframe=0) or ((Subframe=2) and Interpolation) then begin
    StartIndex:=((aChannel.LTPMemoryLength-Lag)-aChannel.LPCOrder)-(PasLLMOpusSILKLTPOrder div 2);
    if StartIndex<0 then begin
     StartIndex:=0;
    end;
    if Subframe=2 then begin
     Move(aOutput^[0],aChannel.OutputBuffer[aChannel.LTPMemoryLength],(2*aChannel.SubframeLength)*SizeOf(TPasLLMInt16));
    end;
    SILKLPCAnalysisFilter(@LTPInput[StartIndex],@aChannel.OutputBuffer[StartIndex+(Subframe*aChannel.SubframeLength)],CoefficientsQ12,
                          aChannel.LTPMemoryLength-StartIndex,aChannel.LPCOrder);
    if Subframe=0 then begin
     InverseGainQ31:=TPasLLMInt32(TPasLLMUInt32(SILKSMULWB(InverseGainQ31,aControl.LTPScaleQ14)) shl 2);
    end;
    for Index:=0 to (Lag+(PasLLMOpusSILKLTPOrder div 2))-1 do begin
     LTPState[(LTPBufferIndex-Index)-1]:=SILKSMULWB(InverseGainQ31,LTPInput[(aChannel.LTPMemoryLength-Index)-1]);
    end;
   end else if GainAdjustmentQ16<>(1 shl 16) then begin
    for Index:=0 to (Lag+(PasLLMOpusSILKLTPOrder div 2))-1 do begin
     LTPState[(LTPBufferIndex-Index)-1]:=SILKSMULWW(GainAdjustmentQ16,LTPState[(LTPBufferIndex-Index)-1]);
    end;
   end;

   // The long-term prediction
   Base:=(LTPBufferIndex-Lag)+(PasLLMOpusSILKLTPOrder div 2);
   for Index:=0 to aChannel.SubframeLength-1 do begin
    LTPPredictionQ13:=2;
    LTPPredictionQ13:=SILKSMLAWB(LTPPredictionQ13,LTPState[Base+Index],TapsQ14[0]);
    LTPPredictionQ13:=SILKSMLAWB(LTPPredictionQ13,LTPState[(Base+Index)-1],TapsQ14[1]);
    LTPPredictionQ13:=SILKSMLAWB(LTPPredictionQ13,LTPState[(Base+Index)-2],TapsQ14[2]);
    LTPPredictionQ13:=SILKSMLAWB(LTPPredictionQ13,LTPState[(Base+Index)-3],TapsQ14[3]);
    LTPPredictionQ13:=SILKSMLAWB(LTPPredictionQ13,LTPState[(Base+Index)-4],TapsQ14[4]);
    Residual[Index]:=TPasLLMInt32(TPasLLMUInt32(aChannel.Excitation[(Subframe*aChannel.SubframeLength)+Index])+(TPasLLMUInt32(LTPPredictionQ13) shl 1));
    LTPState[LTPBufferIndex]:=TPasLLMInt32(TPasLLMUInt32(Residual[Index]) shl 1);
    inc(LTPBufferIndex);
   end;

  end else begin
   Move(aChannel.Excitation[Subframe*aChannel.SubframeLength],Residual[0],aChannel.SubframeLength*SizeOf(TPasLLMInt32));
  end;

  // The short-term prediction and the gain
  Output:=@aOutput^[Subframe*aChannel.SubframeLength];
  for Index:=0 to aChannel.SubframeLength-1 do begin
   LPCPredictionQ10:=PasLLMAudioShiftRight32(aChannel.LPCOrder,1);
   for Tap:=0 to aChannel.LPCOrder-1 do begin
    LPCPredictionQ10:=SILKSMLAWB(LPCPredictionQ10,State[((PasLLMOpusSILKMaximumLPCOrder+Index)-1)-Tap],CoefficientsQ12[Tap]);
   end;
   State[PasLLMOpusSILKMaximumLPCOrder+Index]:=SILKSaturate32(TPasLLMInt64(Residual[Index])+SILKLeftShiftSaturate32(LPCPredictionQ10,4));
   Output^[Index]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(SILKSMULWW(State[PasLLMOpusSILKMaximumLPCOrder+Index],GainQ10),8)));
  end;
  Move(State[aChannel.SubframeLength],State[0],PasLLMOpusSILKMaximumLPCOrder*SizeOf(TPasLLMInt32));

 end;
 Move(State[0],aChannel.LPCState[0],PasLLMOpusSILKMaximumLPCOrder*SizeOf(TPasLLMInt32));

end;

// A lost frame concealed: the last pitch period of the output repeated and fading for a voiced history, silence
// otherwise
procedure SILKConceal(var aChannel:TPasLLMOpusSILKChannel;const aOutput:PPasLLMOpusSILKInt16Array);
var Index,Period,Memory,Gain:TPasLLMInt32;
begin
 inc(aChannel.LossCount);
 Memory:=aChannel.LTPMemoryLength;
 Period:=aChannel.LagPrevious;
 if ((aChannel.PreviousSignalType=SILKTypeVoiced) and (Period>0)) and (Period<Memory) then begin
  Gain:=Max(0,32768-(aChannel.LossCount*4096));
  for Index:=0 to aChannel.FrameLength-1 do begin
   aOutput^[Index]:=TPasLLMInt16(SILKSaturate16(PasLLMAudioShiftRight32(TPasLLMInt32(aChannel.OutputBuffer[(Memory-Period)+(Index mod Period)])*Gain,15)));
  end;
 end else begin
  for Index:=0 to aChannel.FrameLength-1 do begin
   aOutput^[Index]:=0;
  end;
 end;
end;

// One frame of one channel: decoded or concealed, the output buffer moved on
procedure SILKDecodeFrame(var aChannel:TPasLLMOpusSILKChannel;const aDecoder:TPasLLMOpusRangeDecoder;const aOutput:PPasLLMOpusSILKInt16Array;
                          const aLoss:TPasLLMOpusSILKLoss;const aCondition:TPasLLMInt32);
var Control:TPasLLMOpusSILKControl;
    Pulses:TPasLLMOpusSILKPulses;
    FrameLength,Moved:TPasLLMInt32;
begin
 FrameLength:=aChannel.FrameLength;
 if (assigned(aDecoder) and (aLoss=TPasLLMOpusSILKLoss.None)) or
    ((assigned(aDecoder) and (aLoss=TPasLLMOpusSILKLoss.Redundancy)) and aChannel.LBRRFlags[aChannel.FramesDecoded]) then begin
  SILKDecodeIndices(aChannel,aDecoder,aChannel.FramesDecoded,aLoss=TPasLLMOpusSILKLoss.Redundancy,aCondition);
  SILKDecodePulses(aDecoder,Pulses,aChannel.Indices.SignalType,aChannel.Indices.QuantizationOffsetType,aChannel.FrameLength);
  SILKDecodeParameters(aChannel,Control,aCondition);
  FrameLength:=aChannel.FrameLength;
  SILKDecodeCore(aChannel,Control,aOutput,Pulses);
  aChannel.LossCount:=0;
  aChannel.PreviousSignalType:=aChannel.Indices.SignalType;
  aChannel.FirstFrameAfterReset:=false;
  aChannel.LagPrevious:=Control.PitchLags[aChannel.Subframes-1];
 end else begin
  SILKConceal(aChannel,aOutput);
 end;
 Moved:=aChannel.LTPMemoryLength-FrameLength;
 Move(aChannel.OutputBuffer[FrameLength],aChannel.OutputBuffer[0],Moved*SizeOf(TPasLLMInt16));
 Move(aOutput^[0],aChannel.OutputBuffer[Moved],FrameLength*SizeOf(TPasLLMInt16));
end;

// The two predictors of the side from the mid (section 4.2.7.1), the second taken off the first
procedure SILKStereoDecodePredictors(const aDecoder:TPasLLMOpusRangeDecoder;out aPredictors:TPasLLMOpusSILKPredictors);
var Joint,Channel,Low,Step:TPasLLMInt32;
    Indices:TPasLLMOpusSILKInterleaveStereo;
begin
 Joint:=aDecoder.DecodeICDF(PasLLMOpusSILKStereoPredictionJointICDF,8);
 Indices[0,2]:=Joint div 5;
 Indices[1,2]:=Joint-(5*Indices[0,2]);
 for Channel:=0 to 1 do begin
  Indices[Channel,0]:=aDecoder.DecodeICDF(PasLLMOpusSILKUniform3ICDF,8);
  Indices[Channel,1]:=aDecoder.DecodeICDF(PasLLMOpusSILKUniform5ICDF,8);
 end;
 for Channel:=0 to 1 do begin
  inc(Indices[Channel,0],3*Indices[Channel,2]);
  Low:=PasLLMOpusSILKStereoPredictionQuantQ13[Indices[Channel,0]];
  Step:=SILKSMULWB(PasLLMOpusSILKStereoPredictionQuantQ13[Indices[Channel,0]+1]-Low,6554);
  aPredictors[Channel]:=SILKSMLABB(Low,Step,(2*Indices[Channel,1])+1);
 end;
 dec(aPredictors[0],aPredictors[1]);
end;

// Mid and side into left and right (section 4.2.8): the side predicted from the mid by predictors interpolated over
// the first 8 ms, both delayed by one sample
procedure SILKStereoMSToLR(var aStereo:TPasLLMOpusSILKStereo;var aMid,aSide:TPasLLMOpusSILKStereoFrame;
                           const aPredictors:TPasLLMOpusSILKPredictors;const aRateKHz,aFrameLength:TPasLLMInt32);
var Index,Denominator,Delta0,Delta1,Predictor0,Predictor1,Sum,Difference:TPasLLMInt32;
begin

 // The last two samples of the frame before in front, those of this frame kept for the next
 aMid[0]:=aStereo.Mid[0];
 aMid[1]:=aStereo.Mid[1];
 aSide[0]:=aStereo.Side[0];
 aSide[1]:=aStereo.Side[1];
 aStereo.Mid[0]:=aMid[aFrameLength];
 aStereo.Mid[1]:=aMid[aFrameLength+1];
 aStereo.Side[0]:=aSide[aFrameLength];
 aStereo.Side[1]:=aSide[aFrameLength+1];

 // The prediction added to the side
 Predictor0:=aStereo.PredictorsPreviousQ13[0];
 Predictor1:=aStereo.PredictorsPreviousQ13[1];
 Denominator:=(1 shl 16) div (SILKStereoInterpolationMilliseconds*aRateKHz);
 Delta0:=SILKRShiftRound(SILKSMULBB(aPredictors[0]-aStereo.PredictorsPreviousQ13[0],Denominator),16);
 Delta1:=SILKRShiftRound(SILKSMULBB(aPredictors[1]-aStereo.PredictorsPreviousQ13[1],Denominator),16);
 for Index:=0 to aFrameLength-1 do begin
  if Index<(SILKStereoInterpolationMilliseconds*aRateKHz) then begin
   inc(Predictor0,Delta0);
   inc(Predictor1,Delta1);
  end else if Index=(SILKStereoInterpolationMilliseconds*aRateKHz) then begin
   Predictor0:=aPredictors[0];
   Predictor1:=aPredictors[1];
  end;
  Sum:=((TPasLLMInt32(aMid[Index])+aMid[Index+2])+(TPasLLMInt32(aMid[Index+1]) shl 1)) shl 9;
  Sum:=SILKSMLAWB(TPasLLMInt32(aSide[Index+1]) shl 8,Sum,Predictor0);
  Sum:=SILKSMLAWB(Sum,TPasLLMInt32(aMid[Index+1]) shl 11,Predictor1);
  aSide[Index+1]:=TPasLLMInt16(SILKSaturate16(SILKRShiftRound(Sum,8)));
 end;
 aStereo.PredictorsPreviousQ13:=aPredictors;

 // Left and right
 for Index:=0 to aFrameLength-1 do begin
  Sum:=TPasLLMInt32(aMid[Index+1])+aSide[Index+1];
  Difference:=TPasLLMInt32(aMid[Index+1])-aSide[Index+1];
  aMid[Index+1]:=TPasLLMInt16(SILKSaturate16(Sum));
  aSide[Index+1]:=TPasLLMInt16(SILKSaturate16(Difference));
 end;

end;

{ TPasLLMOpusSILKDecoder }

constructor TPasLLMOpusSILKDecoder.Create(const aChannels:TPasLLMInt32);
begin
 inherited Create;
 fChannels:=Min(Max(aChannels,1),2);
 fChannelsInternal:=0;
 fChannelsAPI:=0;
 Reset;
end;

destructor TPasLLMOpusSILKDecoder.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMOpusSILKDecoder.Reset;
begin
 SILKChannelInitialize(fChannelStates[0]);
 SILKChannelInitialize(fChannelStates[1]);
 FillChar(fStereo,SizeOf(TPasLLMOpusSILKStereo),0);
 fPreviousDecodeOnlyMiddle:=false;
end;

function TPasLLMOpusSILKDecoder.Decode(const aDecoder:TPasLLMOpusRangeDecoder;const aLoss:TPasLLMOpusSILKLoss;const aNewPacket:boolean;
                                       const aPayloadMilliseconds,aStreamChannels,aInternalRate:TPasLLMInt32;const aOutput:PPasLLMDouble;
                                       out aSamples:TPasLLMInt32):boolean;
var Channel,Frame,FrameIndex,Condition,RateKHz,FrameLength,Count,Index,Symbol:TPasLLMInt32;
    DecodeOnlyMiddle,HasSide,StereoToMono:boolean;
    Predictors:TPasLLMOpusSILKPredictors;
    Pulses:TPasLLMOpusSILKPulses;
    Output:PPasLLMOpusSILKDoubleArray;
begin

 result:=false;
 aSamples:=0;
 Output:=PPasLLMOpusSILKDoubleArray(aOutput);
 if (aStreamChannels<1) or (aStreamChannels>2) then begin
  exit;
 end;

 // The first frame of a packet sets the frames per packet and the internal rate
 if aNewPacket then begin
  for Channel:=0 to aStreamChannels-1 do begin
   fChannelStates[Channel].FramesDecoded:=0;
  end;
 end;
 if aStreamChannels>fChannelsInternal then begin
  SILKChannelInitialize(fChannelStates[1]);
 end;
 StereoToMono:=((aStreamChannels=1) and (fChannelsInternal=2)) and (aInternalRate=(1000*fChannelStates[0].RateKHz));
 if fChannelStates[0].FramesDecoded=0 then begin
  RateKHz:=PasLLMAudioShiftRight32(aInternalRate,10)+1;
  if ((RateKHz<>8) and (RateKHz<>12)) and (RateKHz<>16) then begin
   exit;
  end;
  for Channel:=0 to aStreamChannels-1 do begin
   case aPayloadMilliseconds of
    0,10:begin
     fChannelStates[Channel].FramesPerPacket:=1;
     fChannelStates[Channel].Subframes:=2;
    end;
    20:begin
     fChannelStates[Channel].FramesPerPacket:=1;
     fChannelStates[Channel].Subframes:=4;
    end;
    40:begin
     fChannelStates[Channel].FramesPerPacket:=2;
     fChannelStates[Channel].Subframes:=4;
    end;
    60:begin
     fChannelStates[Channel].FramesPerPacket:=3;
     fChannelStates[Channel].Subframes:=4;
    end;
    else begin
     exit;
    end;
   end;
   SILKChannelSetRate(fChannelStates[Channel],RateKHz);
  end;
 end;
 if ((fChannels=2) and (aStreamChannels=2)) and ((fChannelsAPI=1) or (fChannelsInternal=1)) then begin
  fStereo.PredictorsPreviousQ13[0]:=0;
  fStereo.PredictorsPreviousQ13[1]:=0;
  fStereo.Side[0]:=0;
  fStereo.Side[1]:=0;
  fChannelStates[1].Resampler:=fChannelStates[0].Resampler;
  fChannelStates[1].ResamplerReady:=fChannelStates[0].ResamplerReady;
 end;
 fChannelsAPI:=fChannels;
 fChannelsInternal:=aStreamChannels;

 // The voice activity and redundancy flags at the start of a packet, the redundant frames read past
 if ((aLoss<>TPasLLMOpusSILKLoss.Lost) and (fChannelStates[0].FramesDecoded=0)) and assigned(aDecoder) then begin
  for Channel:=0 to aStreamChannels-1 do begin
   for Frame:=0 to fChannelStates[Channel].FramesPerPacket-1 do begin
    fChannelStates[Channel].VADFlags[Frame]:=aDecoder.DecodeBitLogP(1);
   end;
   fChannelStates[Channel].LBRRFlag:=aDecoder.DecodeBitLogP(1);
  end;
  for Channel:=0 to aStreamChannels-1 do begin
   for Frame:=0 to 2 do begin
    fChannelStates[Channel].LBRRFlags[Frame]:=false;
   end;
   if fChannelStates[Channel].LBRRFlag then begin
    if fChannelStates[Channel].FramesPerPacket=1 then begin
     fChannelStates[Channel].LBRRFlags[0]:=true;
    end else begin
     if fChannelStates[Channel].FramesPerPacket=2 then begin
      Symbol:=aDecoder.DecodeICDF(PasLLMOpusSILKLBRRFlags2ICDF,8)+1;
     end else begin
      Symbol:=aDecoder.DecodeICDF(PasLLMOpusSILKLBRRFlags3ICDF,8)+1;
     end;
     for Frame:=0 to fChannelStates[Channel].FramesPerPacket-1 do begin
      fChannelStates[Channel].LBRRFlags[Frame]:=((Symbol shr Frame) and 1)<>0;
     end;
    end;
   end;
  end;
  if aLoss=TPasLLMOpusSILKLoss.None then begin
   for Frame:=0 to fChannelStates[0].FramesPerPacket-1 do begin
    for Channel:=0 to aStreamChannels-1 do begin
     if fChannelStates[Channel].LBRRFlags[Frame] then begin
      if (aStreamChannels=2) and (Channel=0) then begin
       SILKStereoDecodePredictors(aDecoder,Predictors);
       if not fChannelStates[1].LBRRFlags[Frame] then begin
        aDecoder.DecodeICDF(PasLLMOpusSILKStereoOnlyMidICDF,8);
       end;
      end;
      if (Frame>0) and fChannelStates[Channel].LBRRFlags[Frame-1] then begin
       Condition:=SILKCodeConditionally;
      end else begin
       Condition:=SILKCodeIndependently;
      end;
      SILKDecodeIndices(fChannelStates[Channel],aDecoder,Frame,true,Condition);
      SILKDecodePulses(aDecoder,Pulses,fChannelStates[Channel].Indices.SignalType,fChannelStates[Channel].Indices.QuantizationOffsetType,
                       fChannelStates[Channel].FrameLength);
     end;
    end;
   end;
  end;
 end;

 // The stereo predictors and whether the side is left out
 DecodeOnlyMiddle:=false;
 Predictors[0]:=0;
 Predictors[1]:=0;
 if aStreamChannels=2 then begin
  FrameIndex:=fChannelStates[0].FramesDecoded;
  if assigned(aDecoder) and
     ((aLoss=TPasLLMOpusSILKLoss.None) or ((aLoss=TPasLLMOpusSILKLoss.Redundancy) and fChannelStates[0].LBRRFlags[FrameIndex])) then begin
   SILKStereoDecodePredictors(aDecoder,Predictors);
   if ((aLoss=TPasLLMOpusSILKLoss.None) and (not fChannelStates[1].VADFlags[FrameIndex])) or
      ((aLoss=TPasLLMOpusSILKLoss.Redundancy) and (not fChannelStates[1].LBRRFlags[FrameIndex])) then begin
    DecodeOnlyMiddle:=aDecoder.DecodeICDF(PasLLMOpusSILKStereoOnlyMidICDF,8)<>0;
   end;
  end else begin
   Predictors:=fStereo.PredictorsPreviousQ13;
  end;
 end;

 // The side starts anew in the first frame that codes it again
 if ((aStreamChannels=2) and (not DecodeOnlyMiddle)) and fPreviousDecodeOnlyMiddle then begin
  FillChar(fChannelStates[1].OutputBuffer,SizeOf(TPasLLMOpusSILKOutputBuffer),0);
  FillChar(fChannelStates[1].LPCState,SizeOf(TPasLLMOpusSILKLPCState),0);
  fChannelStates[1].LagPrevious:=100;
  fChannelStates[1].LastGainIndex:=10;
  fChannelStates[1].PreviousSignalType:=SILKTypeNoVoiceActivity;
  fChannelStates[1].FirstFrameAfterReset:=true;
 end;
 if aLoss=TPasLLMOpusSILKLoss.None then begin
  HasSide:=not DecodeOnlyMiddle;
 end else begin
  HasSide:=(not fPreviousDecodeOnlyMiddle) or
           (((aStreamChannels=2) and (aLoss=TPasLLMOpusSILKLoss.Redundancy)) and
            fChannelStates[1].LBRRFlags[fChannelStates[1].FramesDecoded]);
 end;

 // The frame of each channel
 FrameLength:=fChannelStates[0].FrameLength;
 for Channel:=0 to aStreamChannels-1 do begin
  if (Channel=0) or HasSide then begin
   FrameIndex:=fChannelStates[0].FramesDecoded-Channel;
   if FrameIndex<=0 then begin
    Condition:=SILKCodeIndependently;
   end else if aLoss=TPasLLMOpusSILKLoss.Redundancy then begin
    if fChannelStates[Channel].LBRRFlags[FrameIndex-1] then begin
     Condition:=SILKCodeConditionally;
    end else begin
     Condition:=SILKCodeIndependently;
    end;
   end else if (Channel>0) and fPreviousDecodeOnlyMiddle then begin
    Condition:=SILKCodeIndependentlyNoLTPScaling;
   end else begin
    Condition:=SILKCodeConditionally;
   end;
   SILKDecodeFrame(fChannelStates[Channel],aDecoder,@fFrames[Channel][2],aLoss,Condition);
  end else begin
   for Index:=0 to FrameLength-1 do begin
    fFrames[Channel][2+Index]:=0;
   end;
  end;
  inc(fChannelStates[Channel].FramesDecoded);
 end;

 // Left and right, or the mono frame delayed like a stereo one
 if (fChannels=2) and (aStreamChannels=2) then begin
  SILKStereoMSToLR(fStereo,fFrames[0],fFrames[1],Predictors,fChannelStates[0].RateKHz,FrameLength);
 end else begin
  fFrames[0][0]:=fStereo.Mid[0];
  fFrames[0][1]:=fStereo.Mid[1];
  fStereo.Mid[0]:=fFrames[0][FrameLength];
  fStereo.Mid[1]:=fFrames[0][FrameLength+1];
 end;

 // Resampled to 48 kHz, interleaved
 Count:=(FrameLength*48000) div (fChannelStates[0].RateKHz*1000);
 for Channel:=0 to Min(fChannels,aStreamChannels)-1 do begin
  SILKResamplerProcess(fChannelStates[Channel].Resampler,@fResampled[0],@fFrames[Channel][1],FrameLength);
  for Index:=0 to Count-1 do begin
   Output^[(Index*fChannels)+Channel]:=fResampled[Index]*(1.0/32768.0);
  end;
 end;
 if (fChannels=2) and (aStreamChannels=1) then begin
  if StereoToMono then begin
   SILKResamplerProcess(fChannelStates[1].Resampler,@fResampled[0],@fFrames[0][1],FrameLength);
   for Index:=0 to Count-1 do begin
    Output^[(Index*2)+1]:=fResampled[Index]*(1.0/32768.0);
   end;
  end else begin
   for Index:=0 to Count-1 do begin
    Output^[(Index*2)+1]:=Output^[Index*2];
   end;
  end;
 end;

 // The state for the next frame
 if aLoss=TPasLLMOpusSILKLoss.Lost then begin
  for Channel:=0 to fChannelsInternal-1 do begin
   fChannelStates[Channel].LastGainIndex:=10;
  end;
 end else begin
  fPreviousDecodeOnlyMiddle:=DecodeOnlyMiddle;
 end;
 aSamples:=Count;
 result:=true;

end;

end.
