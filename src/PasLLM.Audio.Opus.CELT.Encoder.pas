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
unit PasLLM.Audio.Opus.CELT.Encoder;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// The transform layer of Opus, CELT (RFC 6716, sections 4.3 and 5.3), as an encoder of frames of 20 ms at 48 kHz with
// one or two channels: each frame is written so that the decoder of section 4.3 reads back what was meant, symbol by
// symbol, through the range encoder of section 5.1.
//
// A frame takes 960 new samples per channel. They are scaled to the range of the decoder (32768 for full scale),
// pre-emphasized with 1-0.85/z and, where they are periodic, pre-filtered by a comb at their pitch (section 5.3.1),
// the inverse of the post-filter of the decoder; together with the last 120 samples of the frame before they are
// windowed (the low-overlap window of section 4.3.7: the power-complementary slope of 120 samples at each end, ones in
// between) and transformed by one MDCT of 1920 samples into 960 bins, or, where a sudden rise of the level was found,
// by eight MDCTs of 240 samples whose 120 bins each are interleaved. The bins are gathered into the 21 bands of table
// 55, and each band is split into its energy and its shape, a vector of unit norm.
//
// The energies are coded in the base-2 log domain less the mean of each band: coarsely in steps of 6 dB, predicted
// from the band below and, unless the frame is coded as "intra", from the frame before, the residual with the Laplace
// model of the band; both ways are tried and the cheaper is kept. What the bit allocation gives the fine energy
// refines each band in raw bits, and bits left at the end refine further.
//
// The allocation (section 4.3.3) is computed exactly as the decoder computes it: from the static table, the caps of
// the bands, the trim, the boosts, the reservations of the anti-collapse, skip, intensity and dual stereo symbols, the
// interpolation in steps of 1/64, the skipping of bands at the top, and the split of each band between fine energy
// and shape. The shapes are coded band by band with the pyramid vector quantizer: rotated for spreading, searched
// greedily for the K pulses nearest in angle, and indexed combinatorially. A band too large for one codebook of 32
// bits is split in two halves with the angle between them coded, and so are the two channels of a stereo band: as mid
// and side, as their intensity above a band chosen by the bit rate, or as left and right where they are too unalike.
// The balance of the bits used against the ones allocated is carried from band to band as the decoder carries it.
//
// The choices that are the encoder's own: a transient by the rise of the energy of a block of 60 samples over the
// decaying level before it; the pitch by the normalized correlation, searched coarsely at a quarter of the rate and
// refined; the time-frequency resolution of each band by how sparse its shape becomes, over the bands by the
// algorithm of Viterbi; the spreading by how peaky the shapes of the wider bands are; the trim by the tilt of the
// spectrum; boosts for bands that stand out of their neighborhood; left and right apart where they are too unalike,
// intensity above a band given by the rate. A frame takes the size it is given (constant bit rate), except a frame of
// digital silence, which takes two bytes.
//
// The tables of the mode and of the codebooks, the integer helpers, the FFT and the allocation are shared with the
// decoder, and the range encoder lives with the range decoder.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Opus.RangeCoder,
     PasLLM.Audio.Opus.CELT;

type { TPasLLMOpusCELTMDCT }

     // The MDCT of 2N samples into N bins, of which N+L are given: the low-overlap window puts (N-L)/2 zeros before
     // and after them and slopes of L samples at their ends. The 2N samples are folded onto N, whose DCT-IV is taken
     // through a complex FFT of N/2
     TPasLLMOpusCELTMDCT=class
      private
       fCount:TPasLLMInt32;
       fOverlap:TPasLLMInt32;
       fScale:TPasLLMDouble;
       fFFT:TPasLLMOpusCELTFFT;
       fWindow:TPasLLMOpusCELTValues;
       fFrame:TPasLLMOpusCELTValues;
       fFolded:TPasLLMOpusCELTValues;
       fPreTwiddles:TPasLLMOpusCELTComplexValues;
       fPostTwiddles:TPasLLMOpusCELTComplexValues;
       fWorkIn:TPasLLMOpusCELTComplexValues;
       fWorkOut:TPasLLMOpusCELTComplexValues;
      public
       constructor Create(const aCount,aOverlap:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // The N bins of the N+L samples at aInput, written at aOutput every aStride
       procedure Forward(const aInput,aOutput:PPasLLMOpusCELTDoubleArray;const aStride:TPasLLMInt32);
      public
       property Count:TPasLLMInt32 read fCount;
     end;

     { TPasLLMOpusCELTEncoder }

     // The encoder of the frames of one Opus stream of one or two channels in the CELT mode
     TPasLLMOpusCELTEncoder=class
      public
       const FrameSize=960;
             Overlap=120;
             CountBands=21;
             MaximumFrameBytes=1275;
      private
       fChannels:TPasLLMInt32;
       fEnd:TPasLLMInt32;
       fRangeEncoder:TPasLLMOpusRangeEncoder;
       fLongMDCT:TPasLLMOpusCELTMDCT;
       fShortMDCT:TPasLLMOpusCELTMDCT;
       // Per channel: the pre-emphasized samples before the pre-filter (the 1024 before this frame and its 960), the
       // window of the transform after the pre-filter (the last 120 samples of the frame before and the 960 of this
       // one), the memory of the pre-emphasis, the bins, the shapes
       fRaw:TPasLLMOpusCELTChannelValues;
       fInput:TPasLLMOpusCELTChannelValues;
       fPreemphasis:TPasLLMOpusCELTChannelNumbers;
       fFrequencies:TPasLLMOpusCELTChannelValues;
       fShapes:TPasLLMOpusCELTChannelValues;
       // The pitch pre-filter: the window squared of its cross-fade, the period, gain and tap set of the frame before
       // as the decoder holds them, the signals of the pitch search
       fWindowSquares:TPasLLMOpusCELTValues;
       fPrefilterPeriod:TPasLLMInt32;
       fPrefilterGain:TPasLLMDouble;
       fPrefilterTapset:TPasLLMInt32;
       fPitchSignal:TPasLLMOpusCELTValues;
       fPitchDecimated:TPasLLMOpusCELTValues;
       // The energies of the frame, linear and in the log domain less the means, the energies as the decoder holds
       // them, and what their quantization left over
       fBandEnergies:TPasLLMOpusCELTChannelBandValues;
       fBandLogEnergies:TPasLLMOpusCELTChannelBandValues;
       fOldBandEnergies:TPasLLMOpusCELTChannelBandValues;
       fEnergyErrors:TPasLLMOpusCELTChannelBandValues;
       // The analysis carried from frame to frame: the level the transient detection compares with, the average and
       // the last decision of the spreading, the bands coded in the frame before
       fTransientLevels:TPasLLMOpusCELTChannelNumbers;
       fSpreadAverage:TPasLLMInt32;
       fLastSpread:TPasLLMInt32;
       fLastCodedBands:TPasLLMInt32;
       fFinalRange:TPasLLMUInt32;
       // The allocation of the frame
       fCaps:TPasLLMOpusCELTBandIntegers;
       fOffsets:TPasLLMOpusCELTBandIntegers;
       fTFResolutions:TPasLLMOpusCELTBandIntegers;
       fPulses:TPasLLMOpusCELTBandIntegers;
       fFineQuant:TPasLLMOpusCELTBandIntegers;
       fFinePriority:TPasLLMOpusCELTBandIntegers;
       // The context of the coding of the shapes
       fRemainingBits:TPasLLMInt32;
       fBand:TPasLLMInt32;
       fSpread:TPasLLMInt32;
       fIntensity:TPasLLMInt32;
       fTFChange:TPasLLMInt32;
       fAvoidSplitNoise:boolean;
       fPulseVector:TPasLLMOpusCELTIntegers;
       fMagnitudes:TPasLLMOpusCELTValues;
       fDoubled:TPasLLMOpusCELTValues;
       fReordered:TPasLLMOpusCELTValues;
       procedure Preemphasize(const aInput:PPasLLMOpusCELTDoubleArray);
       function PitchCorrelation(const aPeriod:TPasLLMInt32;const aFrameEnergy:TPasLLMDouble;out aGain:TPasLLMDouble):TPasLLMDouble;
       function PitchAnalysis(out aPeriod:TPasLLMInt32):TPasLLMInt32;
       procedure Prefilter(const aPeriod:TPasLLMInt32;const aGain:TPasLLMDouble;const aTapset:TPasLLMInt32);
       function DetectTransient:boolean;
       procedure Transform(const aShortBlocks:boolean);
       procedure ComputeEnergies;
       function EncodeCoarseEnergyPass(const aIntra:boolean;const aBudget:TPasLLMInt32;const aMaximumDecay:TPasLLMDouble):TPasLLMInt32;
       procedure EncodeCoarseEnergy(const aBudget,aFrameBytes:TPasLLMInt32);
       procedure AnalyzeTF(const aTransient:boolean);
       procedure EncodeTF(const aTransient:boolean;const aBudget:TPasLLMInt32);
       function SpreadingDecision:TPasLLMInt32;
       function TrimAnalysis(const aBitRate:TPasLLMInt32):TPasLLMInt32;
       function DualStereoAnalysis:boolean;
       function IntensityOfRate(const aBitRate:TPasLLMInt32):TPasLLMInt32;
       procedure DynamicAllocation(const aBitRate,aFrameBytes:TPasLLMInt32);
       function ComputeAllocation(const aTrim:TPasLLMInt32;var aIntensity:TPasLLMInt32;var aDualStereo:boolean;const aTotal:TPasLLMInt32;
                                  out aBalance:TPasLLMInt32):TPasLLMInt32;
       procedure EncodeFineEnergy;
       procedure EncodeFinalEnergy(const aBitsLeft:TPasLLMInt32);
       procedure QuantizeAllBands(const aShortBlocks,aDualStereo:boolean;const aIntensity,aTotalBits,aBalance,aCodedBands:TPasLLMInt32);
       procedure QuantizeBand(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32);
       procedure QuantizeBandStereo(const aX,aY:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32);
       procedure QuantizePartition(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks,aLM:TPasLLMInt32);
       function ComputeTheta(const aX,aY:PPasLLMOpusCELTDoubleArray;const aN:TPasLLMInt32;var aBits:TPasLLMInt32;const aBlocks0,aLM:TPasLLMInt32;
                             const aStereo:boolean;out aDelta,aQAlloc:TPasLLMInt32):TPasLLMInt32;
       procedure AlgebraicQuantize(const aX:PPasLLMOpusCELTDoubleArray;const aN,aK,aBlocks:TPasLLMInt32);
       procedure SearchPulses(const aX:PPasLLMOpusCELTDoubleArray;const aN,aK:TPasLLMInt32);
       procedure EncodePulses(const aN,aK:TPasLLMInt32);
      public
       // An encoder of aChannels (1 or 2) whose coded bands end before aEndBand (21 for the full band of 20 kHz, 13
       // for the narrow band of 4 kHz)
       constructor Create(const aChannels,aEndBand:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // One frame of 960 samples per channel at 48 kHz, one channel after the other at aInput, full scale at +-1.0,
       // coded into aFrameBytes (2 to 1275) bytes at aOutput; the bytes written are returned
       function EncodeFrame(const aInput:PPasLLMDouble;const aFrameBytes:TPasLLMInt32;const aOutput:TPasLLMPointer):TPasLLMInt32;
      public
       property Channels:TPasLLMInt32 read fChannels;
       property EndBand:TPasLLMInt32 read fEnd;
       // The range of the coder after the last frame, the same as the decoder's after it
       property FinalRange:TPasLLMUInt32 read fFinalRange;
     end;

implementation

const CELTFrameLM=3;
      CELTBlocks=8;
      CELTPitchDecimation=4;

type TPasLLMOpusCELTEncoderIntegerArray=array[0..65535] of TPasLLMInt32;
     PPasLLMOpusCELTEncoderIntegerArray=^TPasLLMOpusCELTEncoderIntegerArray;

// The sum of the products of aCount pairs, in four sums of every fourth
function CELTDotProduct(const aA,aB:PPasLLMOpusCELTDoubleArray;const aCount:TPasLLMInt32):TPasLLMDouble;
var Index,Quads:TPasLLMInt32;
    Sum0,Sum1,Sum2,Sum3:TPasLLMDouble;
begin
 Sum0:=0.0;
 Sum1:=0.0;
 Sum2:=0.0;
 Sum3:=0.0;
 Quads:=aCount and (not 3);
 Index:=0;
 while Index<Quads do begin
  Sum0:=Sum0+(aA^[Index]*aB^[Index]);
  Sum1:=Sum1+(aA^[Index+1]*aB^[Index+1]);
  Sum2:=Sum2+(aA^[Index+2]*aB^[Index+2]);
  Sum3:=Sum3+(aA^[Index+3]*aB^[Index+3]);
  inc(Index,4);
 end;
 while Index<aCount do begin
  Sum0:=Sum0+(aA^[Index]*aB^[Index]);
  inc(Index);
 end;
 result:=(Sum0+Sum1)+(Sum2+Sum3);
end;

{ TPasLLMOpusCELTMDCT }

constructor TPasLLMOpusCELTMDCT.Create(const aCount,aOverlap:TPasLLMInt32);
var Index,Half:TPasLLMInt32;
    Angle,Value:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 inherited Create;
 fCount:=aCount;
 fOverlap:=aOverlap;
 Half:=fCount shr 1;
 fFFT:=TPasLLMOpusCELTFFT.Create(Half);

 // The turns before and after the FFT of the DCT-IV
 fPreTwiddles:=nil;
 fPostTwiddles:=nil;
 SetLength(fPreTwiddles,Half);
 SetLength(fPostTwiddles,Half);
 for Index:=0 to Half-1 do begin
  Angle:=(-(pi*((4*Index)+1)))/(4.0*fCount);
  fPreTwiddles[Index].Real:=cos(Angle);
  fPreTwiddles[Index].Imaginary:=sin(Angle);
  Angle:=(-(pi*Index))/fCount;
  fPostTwiddles[Index].Real:=cos(Angle);
  fPostTwiddles[Index].Imaginary:=sin(Angle);
 end;

 // The window over the N+L samples given: sin(pi/2*sin(pi/2*(n+1/2)/L)^2) up, ones, the same down
 fWindow:=nil;
 SetLength(fWindow,fCount+fOverlap);
 for Index:=0 to fOverlap-1 do begin
  Value:=sin((0.5*pi)*sqr(sin(((0.5*pi)*(Index+0.5))/fOverlap)));
  fWindow[Index]:=Value;
  fWindow[(fCount+fOverlap)-(1+Index)]:=Value;
 end;
 for Index:=fOverlap to fCount-1 do begin
  fWindow[Index]:=1.0;
 end;

 // The room of the work
 fFrame:=nil;
 fFolded:=nil;
 fWorkIn:=nil;
 fWorkOut:=nil;
 SetLength(fFrame,2*fCount);
 SetLength(fFolded,fCount);
 SetLength(fWorkIn,Half);
 SetLength(fWorkOut,Half);

 // The scale that the inverse transform of the decoder undoes, in single precision
 Scale:=2.0/fCount;
 fScale:=Scale;

end;

destructor TPasLLMOpusCELTMDCT.Destroy;
begin
 FreeAndNil(fFFT);
 fWindow:=nil;
 fFrame:=nil;
 fFolded:=nil;
 fPreTwiddles:=nil;
 fPostTwiddles:=nil;
 fWorkIn:=nil;
 fWorkOut:=nil;
 inherited Destroy;
end;

procedure TPasLLMOpusCELTMDCT.Forward(const aInput,aOutput:PPasLLMOpusCELTDoubleArray;const aStride:TPasLLMInt32);
var Index,Pad,Half,BinCount:TPasLLMInt32;
    RealPart,ImaginaryPart:TPasLLMDouble;
begin

 BinCount:=fCount;
 Half:=BinCount shr 1;

 // The 2N samples of the window
 Pad:=(BinCount-fOverlap) shr 1;
 for Index:=0 to Pad-1 do begin
  fFrame[Index]:=0.0;
  fFrame[((2*BinCount)-1)-Index]:=0.0;
 end;
 for Index:=0 to (BinCount+fOverlap)-1 do begin
  fFrame[Pad+Index]:=aInput^[Index]*fWindow[Index];
 end;

 // Folded onto N: of the quarters a, b, c, d the values -c reversed - d and a - b reversed
 for Index:=0 to Half-1 do begin
  fFolded[Index]:=(-fFrame[((BinCount+Half)-1)-Index])-fFrame[(BinCount+Half)+Index];
  fFolded[Half+Index]:=fFrame[Index]-fFrame[(BinCount-1)-Index];
 end;

 // The DCT-IV of the N values through a complex FFT of N/2
 for Index:=0 to Half-1 do begin
  RealPart:=fFolded[2*Index];
  ImaginaryPart:=fFolded[(BinCount-1)-(2*Index)];
  fWorkIn[Index].Real:=(RealPart*fPreTwiddles[Index].Real)-(ImaginaryPart*fPreTwiddles[Index].Imaginary);
  fWorkIn[Index].Imaginary:=(RealPart*fPreTwiddles[Index].Imaginary)+(ImaginaryPart*fPreTwiddles[Index].Real);
 end;
 fFFT.Execute(@fWorkIn[0],@fWorkOut[0]);
 for Index:=0 to Half-1 do begin
  RealPart:=(fWorkOut[Index].Real*fPostTwiddles[Index].Real)-(fWorkOut[Index].Imaginary*fPostTwiddles[Index].Imaginary);
  ImaginaryPart:=(fWorkOut[Index].Real*fPostTwiddles[Index].Imaginary)+(fWorkOut[Index].Imaginary*fPostTwiddles[Index].Real);
  aOutput^[(2*Index)*aStride]:=RealPart*fScale;
  aOutput^[((BinCount-1)-(2*Index))*aStride]:=-(ImaginaryPart*fScale);
 end;

end;

{ TPasLLMOpusCELTEncoder }

constructor TPasLLMOpusCELTEncoder.Create(const aChannels,aEndBand:TPasLLMInt32);
var Channel,Band,Index:TPasLLMInt32;
begin

 inherited Create;
 fChannels:=Min(Max(aChannels,1),2);
 fEnd:=Min(Max(aEndBand,13),CountBands);
 fRangeEncoder:=TPasLLMOpusRangeEncoder.Create;
 fLongMDCT:=TPasLLMOpusCELTMDCT.Create(FrameSize,Overlap);
 fShortMDCT:=TPasLLMOpusCELTMDCT.Create(FrameSize div CELTBlocks,Overlap);

 // The pitch pre-filter and its search
 fWindowSquares:=nil;
 SetLength(fWindowSquares,Overlap);
 for Index:=0 to Overlap-1 do begin
  fWindowSquares[Index]:=sqr(sin((0.5*pi)*sqr(sin(((0.5*pi)*(Index+0.5))/Overlap))));
 end;
 fPrefilterPeriod:=0;
 fPrefilterGain:=0.0;
 fPrefilterTapset:=0;
 fPitchSignal:=nil;
 fPitchDecimated:=nil;
 SetLength(fPitchSignal,PasLLMOpusCELTCombMaximumPeriod+FrameSize);
 SetLength(fPitchDecimated,(PasLLMOpusCELTCombMaximumPeriod+FrameSize) div CELTPitchDecimation);

 // The signals and energies of the channels
 for Channel:=0 to 1 do begin
  fRaw[Channel]:=nil;
  fInput[Channel]:=nil;
  fFrequencies[Channel]:=nil;
  fShapes[Channel]:=nil;
  SetLength(fRaw[Channel],PasLLMOpusCELTCombMaximumPeriod+FrameSize);
  SetLength(fInput[Channel],FrameSize+Overlap);
  SetLength(fFrequencies[Channel],FrameSize);
  SetLength(fShapes[Channel],FrameSize);
  FillChar(fRaw[Channel][0],(PasLLMOpusCELTCombMaximumPeriod+FrameSize)*SizeOf(TPasLLMDouble),0);
  FillChar(fInput[Channel][0],(FrameSize+Overlap)*SizeOf(TPasLLMDouble),0);
  fPreemphasis[Channel]:=0.0;
  fTransientLevels[Channel]:=0.0;
  for Band:=0 to CountBands-1 do begin
   fBandEnergies[Channel][Band]:=0.0;
   fBandLogEnergies[Channel][Band]:=0.0;
   fOldBandEnergies[Channel][Band]:=0.0;
   fEnergyErrors[Channel][Band]:=0.0;
  end;
 end;

 // The analysis carried from frame to frame and the room of the coding of the shapes
 fSpreadAverage:=0;
 fLastSpread:=PasLLMOpusCELTSpreadNormal;
 fLastCodedBands:=0;
 fFinalRange:=0;
 fPulseVector:=nil;
 fMagnitudes:=nil;
 fDoubled:=nil;
 fReordered:=nil;
 SetLength(fPulseVector,PasLLMOpusCELTMaximumN+4);
 SetLength(fMagnitudes,PasLLMOpusCELTMaximumN+4);
 SetLength(fDoubled,PasLLMOpusCELTMaximumN+4);
 SetLength(fReordered,PasLLMOpusCELTMaximumN+4);

end;

destructor TPasLLMOpusCELTEncoder.Destroy;
var Channel:TPasLLMInt32;
begin
 FreeAndNil(fRangeEncoder);
 FreeAndNil(fLongMDCT);
 FreeAndNil(fShortMDCT);
 for Channel:=0 to 1 do begin
  fRaw[Channel]:=nil;
  fInput[Channel]:=nil;
  fFrequencies[Channel]:=nil;
  fShapes[Channel]:=nil;
 end;
 fWindowSquares:=nil;
 fPitchSignal:=nil;
 fPitchDecimated:=nil;
 fPulseVector:=nil;
 fMagnitudes:=nil;
 fDoubled:=nil;
 fReordered:=nil;
 inherited Destroy;
end;

// The new samples scaled and pre-emphasized behind the 1024 before them
procedure TPasLLMOpusCELTEncoder.Preemphasize(const aInput:PPasLLMOpusCELTDoubleArray);
var Channel,Index:TPasLLMInt32;
    Memory,Value:TPasLLMDouble;
    Raw:TPasLLMOpusCELTValues;
begin
 for Channel:=0 to fChannels-1 do begin
  Raw:=fRaw[Channel];
  Move(Raw[FrameSize],Raw[0],PasLLMOpusCELTCombMaximumPeriod*SizeOf(TPasLLMDouble));
  Memory:=fPreemphasis[Channel];
  for Index:=0 to FrameSize-1 do begin
   Value:=aInput^[(Channel*FrameSize)+Index]*PasLLMOpusCELTSignalScale;
   Raw[PasLLMOpusCELTCombMaximumPeriod+Index]:=Value-Memory;
   Memory:=Value*PasLLMOpusCELTPreemphasisCoefficient;
  end;
  fPreemphasis[Channel]:=Memory;
 end;
end;

// The normalized correlation of the frame of the mixed channels with itself aPeriod samples before, zero where
// negative, and the gain of the prediction from there
function TPasLLMOpusCELTEncoder.PitchCorrelation(const aPeriod:TPasLLMInt32;const aFrameEnergy:TPasLLMDouble;out aGain:TPasLLMDouble):TPasLLMDouble;
var Cross,Energy:TPasLLMDouble;
    Signal,Back:PPasLLMOpusCELTDoubleArray;
begin
 Signal:=@fPitchSignal[PasLLMOpusCELTCombMaximumPeriod];
 Back:=@fPitchSignal[PasLLMOpusCELTCombMaximumPeriod-aPeriod];
 Cross:=CELTDotProduct(Signal,Back,FrameSize);
 Energy:=CELTDotProduct(Back,Back,FrameSize);
 if (Cross>0.0) and (Energy>0.0) then begin
  result:=Cross/sqrt(Energy*aFrameEnergy);
  aGain:=Cross/Energy;
 end else begin
  result:=0.0;
  aGain:=0.0;
 end;
end;

// The period and gain of the pitch pre-filter (section 5.3.1), the index of the gain returned, -1 for none. The
// channels mixed, decimated by four, give the best of the normalized correlations at the periods of 16 to 1000
// samples; it is refined at the full rate, replaced by the smallest of its submultiples that correlates nearly as
// well, and by the period of the frame before where that does too. The gain is the one of the prediction from one
// period back times the correlation, at most 0.75; none below a correlation of 0.5 (0.4 where the filter was on in the
// frame before)
function TPasLLMOpusCELTEncoder.PitchAnalysis(out aPeriod:TPasLLMInt32):TPasLLMInt32;
const Highest=1000;
var Index,Count,Start,Lag,BestLag,Period,BestPeriod,Divisor,Candidate,CandidatePeriod:TPasLLMInt32;
    Value,FrameEnergy,DecimatedEnergy,BackEnergy,Cross,Score,BestScore,Correlation,BestCorrelation,Gain,BestGain,
    CandidateCorrelation,CandidateGain,Threshold:TPasLLMDouble;
    Decimated:PPasLLMOpusCELTDoubleArray;
    Found:boolean;
begin

 result:=-1;
 aPeriod:=0;

 // The channels mixed, the energy of the frame
 FrameEnergy:=0.0;
 for Index:=0 to (PasLLMOpusCELTCombMaximumPeriod+FrameSize)-1 do begin
  Value:=fRaw[0][Index];
  if fChannels=2 then begin
   Value:=0.5*(Value+fRaw[1][Index]);
  end;
  fPitchSignal[Index]:=Value;
  if Index>=PasLLMOpusCELTCombMaximumPeriod then begin
   FrameEnergy:=FrameEnergy+sqr(Value);
  end;
 end;
 if FrameEnergy<(FrameSize*sqr(PasLLMOpusCELTSignalScale*0.0001)) then begin
  exit;
 end;

 // The coarse search decimated by four
 Decimated:=@fPitchDecimated[0];
 for Index:=0 to ((PasLLMOpusCELTCombMaximumPeriod+FrameSize) div CELTPitchDecimation)-1 do begin
  Decimated^[Index]:=((fPitchSignal[CELTPitchDecimation*Index]+fPitchSignal[(CELTPitchDecimation*Index)+1])+
                      fPitchSignal[(CELTPitchDecimation*Index)+2])+fPitchSignal[(CELTPitchDecimation*Index)+3];
 end;
 Start:=PasLLMOpusCELTCombMaximumPeriod div CELTPitchDecimation;
 Count:=FrameSize div CELTPitchDecimation;
 DecimatedEnergy:=0.0;
 BackEnergy:=0.0;
 for Index:=Start to (Start+Count)-1 do begin
  DecimatedEnergy:=DecimatedEnergy+sqr(Decimated^[Index]);
  BackEnergy:=BackEnergy+sqr(Decimated^[Index-4]);
 end;
 BestScore:=0.0;
 BestLag:=0;
 for Lag:=4 to Highest div CELTPitchDecimation do begin
  Cross:=CELTDotProduct(@Decimated^[Start],@Decimated^[Start-Lag],Count);
  if (Cross>0.0) and (BackEnergy>0.0) then begin
   Score:=Cross/sqrt(BackEnergy*DecimatedEnergy);
   if Score>BestScore then begin
    BestScore:=Score;
    BestLag:=Lag;
   end;
  end;
  BackEnergy:=Max(0.0,(BackEnergy+sqr(Decimated^[(Start-Lag)-1]))-sqr(Decimated^[((Start+Count)-1)-Lag]));
 end;
 if BestLag=0 then begin
  exit;
 end;

 // Refined at the full rate
 BestCorrelation:=0.0;
 BestPeriod:=0;
 BestGain:=0.0;
 for Period:=Max(PasLLMOpusCELTCombMinimumPeriod,(CELTPitchDecimation*BestLag)-4) to Min(Highest,(CELTPitchDecimation*BestLag)+4) do begin
  Correlation:=PitchCorrelation(Period,FrameEnergy,Gain);
  if Correlation>BestCorrelation then begin
   BestCorrelation:=Correlation;
   BestPeriod:=Period;
   BestGain:=Gain;
  end;
 end;
 if BestPeriod=0 then begin
  exit;
 end;

 // The smallest submultiple that correlates nearly as well
 for Divisor:=8 downto 2 do begin
  Candidate:=round(BestPeriod/Divisor);
  if Candidate<(PasLLMOpusCELTCombMinimumPeriod+1) then begin
   continue;
  end;
  Found:=false;
  CandidateCorrelation:=0.0;
  CandidateGain:=0.0;
  CandidatePeriod:=0;
  for Period:=Candidate-1 to Candidate+1 do begin
   Correlation:=PitchCorrelation(Period,FrameEnergy,Gain);
   if (Correlation>=(0.9*BestCorrelation)) and (Correlation>CandidateCorrelation) then begin
    CandidateCorrelation:=Correlation;
    CandidateGain:=Gain;
    CandidatePeriod:=Period;
    Found:=true;
   end;
  end;
  if Found then begin
   BestCorrelation:=CandidateCorrelation;
   BestGain:=CandidateGain;
   BestPeriod:=CandidatePeriod;
   break;
  end;
 end;

 // The period of the frame before where it does about as well
 if (fPrefilterGain>0.0) and (fPrefilterPeriod<>BestPeriod) and (fPrefilterPeriod>=PasLLMOpusCELTCombMinimumPeriod) then begin
  Correlation:=PitchCorrelation(fPrefilterPeriod,FrameEnergy,Gain);
  if Correlation>=(0.95*BestCorrelation) then begin
   BestCorrelation:=Correlation;
   BestGain:=Gain;
   BestPeriod:=fPrefilterPeriod;
  end;
 end;

 // The gain
 if fPrefilterGain>0.0 then begin
  Threshold:=0.4;
 end else begin
  Threshold:=0.5;
 end;
 if BestCorrelation<Threshold then begin
  exit;
 end;
 Gain:=Min(0.75,BestGain*BestCorrelation);
 result:=round(Gain/0.09375)-1;
 if result<0 then begin
  result:=-1;
  exit;
 end;
 result:=Min(result,7);
 if (fPrefilterGain>0.0) and (abs((0.09375*(result+1))-fPrefilterGain)<0.1) then begin
  result:=round(fPrefilterGain/0.09375)-1;
 end;
 aPeriod:=BestPeriod;

end;

// The pre-filter, the inverse of the comb filter of the post-filter of the decoder: the new samples less the gain
// times the taps around one period back, the taps of the frame before cross-faded into the new ones over the first
// 120 samples by the window squared; behind the last 120 filtered samples of the frame before, the window of the
// transform
procedure TPasLLMOpusCELTEncoder.Prefilter(const aPeriod:TPasLLMInt32;const aGain:TPasLLMDouble;const aTapset:TPasLLMInt32);
var Channel,Index,OldPeriod,NewPeriod,Position:TPasLLMInt32;
    Old0,Old1,Old2,New0,New1,New2,OldValue,NewValue,Weight:TPasLLMDouble;
    Raw:PPasLLMOpusCELTDoubleArray;
    Window:TPasLLMOpusCELTValues;
begin

 // The taps of the frame before and of this one
 OldPeriod:=Max(fPrefilterPeriod,PasLLMOpusCELTCombMinimumPeriod);
 NewPeriod:=Max(aPeriod,PasLLMOpusCELTCombMinimumPeriod);
 Old0:=fPrefilterGain*PasLLMOpusCELTCombTaps[fPrefilterTapset,0];
 Old1:=fPrefilterGain*PasLLMOpusCELTCombTaps[fPrefilterTapset,1];
 Old2:=fPrefilterGain*PasLLMOpusCELTCombTaps[fPrefilterTapset,2];
 New0:=aGain*PasLLMOpusCELTCombTaps[aTapset,0];
 New1:=aGain*PasLLMOpusCELTCombTaps[aTapset,1];
 New2:=aGain*PasLLMOpusCELTCombTaps[aTapset,2];

 // Each channel filtered behind the end of the window of the frame before
 for Channel:=0 to fChannels-1 do begin
  Window:=fInput[Channel];
  Move(Window[FrameSize],Window[0],Overlap*SizeOf(TPasLLMDouble));
  Raw:=@fRaw[Channel][0];
  for Index:=0 to FrameSize-1 do begin
   Position:=PasLLMOpusCELTCombMaximumPeriod+Index;
   NewValue:=((New0*Raw^[Position-NewPeriod])+
              (New1*(Raw^[(Position-NewPeriod)+1]+Raw^[(Position-NewPeriod)-1])))+
             (New2*(Raw^[(Position-NewPeriod)+2]+Raw^[(Position-NewPeriod)-2]));
   if Index<Overlap then begin
    OldValue:=((Old0*Raw^[Position-OldPeriod])+
               (Old1*(Raw^[(Position-OldPeriod)+1]+Raw^[(Position-OldPeriod)-1])))+
              (Old2*(Raw^[(Position-OldPeriod)+2]+Raw^[(Position-OldPeriod)-2]));
    Weight:=fWindowSquares[Index];
    Window[Overlap+Index]:=(Raw^[Position]-((1.0-Weight)*OldValue))-(Weight*NewValue);
   end else begin
    Window[Overlap+Index]:=Raw^[Position]-NewValue;
   end;
  end;
 end;

end;

// A transient where the energy of a block of 60 samples of the window, before the pre-filter, rises more than sixfold
// over the level before it, which follows each louder block and decays by 0.6 a block
function TPasLLMOpusCELTEncoder.DetectTransient:boolean;
const BlockSize=60;
      Rise=6.0;
      Decay=0.6;
      EnergyFloor=60.0*((PasLLMOpusCELTSignalScale*0.0005)*(PasLLMOpusCELTSignalScale*0.0005));
var Channel,Block,Index:TPasLLMInt32;
    Energy,Level:TPasLLMDouble;
    Window:PPasLLMOpusCELTDoubleArray;
begin
 result:=false;
 for Channel:=0 to fChannels-1 do begin
  Window:=@fRaw[Channel][PasLLMOpusCELTCombMaximumPeriod-Overlap];
  Level:=fTransientLevels[Channel];
  for Block:=0 to ((FrameSize+Overlap) div BlockSize)-1 do begin
   Energy:=0.0;
   for Index:=Block*BlockSize to ((Block+1)*BlockSize)-1 do begin
    Energy:=Energy+sqr(Window^[Index]);
   end;
   if (Block>=(Overlap div BlockSize)) and (Energy>EnergyFloor) and (Energy>(Rise*Level)) then begin
    result:=true;
   end;
   Level:=Max(Energy,Level*Decay);
   if Block=((FrameSize div BlockSize)-1) then begin
    fTransientLevels[Channel]:=Level;
   end;
  end;
 end;
end;

// One long MDCT, or eight short ones whose bins are interleaved
procedure TPasLLMOpusCELTEncoder.Transform(const aShortBlocks:boolean);
var Channel,Block:TPasLLMInt32;
begin
 for Channel:=0 to fChannels-1 do begin
  if aShortBlocks then begin
   for Block:=0 to CELTBlocks-1 do begin
    fShortMDCT.Forward(@fInput[Channel][Block*(FrameSize div CELTBlocks)],@fFrequencies[Channel][Block],CELTBlocks);
   end;
  end else begin
   fLongMDCT.Forward(@fInput[Channel][0],@fFrequencies[Channel][0],1);
  end;
 end;
end;

// The energy of each band, its log less the mean, and the shape: the bins divided by the energy
procedure TPasLLMOpusCELTEncoder.ComputeEnergies;
var Channel,Band,Index:TPasLLMInt32;
    Sum,Energy,Reciprocal:TPasLLMDouble;
begin
 for Channel:=0 to fChannels-1 do begin
  for Band:=0 to fEnd-1 do begin
   Sum:=1e-27;
   for Index:=CELTBlocks*PasLLMOpusCELTBandEdges[Band] to (CELTBlocks*PasLLMOpusCELTBandEdges[Band+1])-1 do begin
    Sum:=Sum+sqr(fFrequencies[Channel][Index]);
   end;
   Energy:=sqrt(Sum);
   fBandEnergies[Channel][Band]:=Energy;
   fBandLogEnergies[Channel][Band]:=Max(-28.0,log2(Energy)-PasLLMOpusCELTEnergyMeans[Band]);
   Reciprocal:=1.0/Energy;
   for Index:=CELTBlocks*PasLLMOpusCELTBandEdges[Band] to (CELTBlocks*PasLLMOpusCELTBandEdges[Band+1])-1 do begin
    fShapes[Channel][Index]:=fFrequencies[Channel][Index]*Reciprocal;
   end;
  end;
  for Index:=CELTBlocks*PasLLMOpusCELTBandEdges[fEnd] to FrameSize-1 do begin
   fShapes[Channel][Index]:=0.0;
  end;
 end;
end;

// The coarse energy, intra or inter, as section 4.3.2.1 reads it: the residual of the prediction rounded, held back
// from falling faster than aMaximumDecay and from busting the budget, coded with the Laplace model while 15 bits are
// left, then with three values, then with one bit, then not at all; the count of the steps given up for the budget is
// returned
function TPasLLMOpusCELTEncoder.EncodeCoarseEnergyPass(const aIntra:boolean;const aBudget:TPasLLMInt32;const aMaximumDecay:TPasLLMDouble):TPasLLMInt32;
var Band,Channel,Value,Value0,Tell,BitsLeft,Model,Low,Size,Sign,Index,MaximumIndex,Beyond:TPasLLMInt32;
    Coefficient,Beta,Target,OldEnergy,Residual,DecayBound,Quantized:TPasLLMDouble;
    Previous:TPasLLMOpusCELTChannelNumbers;
begin

 // The intra flag and the coefficients of the prediction
 result:=0;
 if (fRangeEncoder.Tell+3)<=aBudget then begin
  fRangeEncoder.EncodeBitLogP(aIntra,3);
 end;
 if aIntra then begin
  Coefficient:=0.0;
  Beta:=4915.0/32768.0;
 end else begin
  Coefficient:=16384.0/32768.0;
  Beta:=6554.0/32768.0;
 end;
 Previous[0]:=0.0;
 Previous[1]:=0.0;

 // The bands, each channel in turn
 for Band:=0 to fEnd-1 do begin
  for Channel:=0 to fChannels-1 do begin

   // The residual of the prediction from the frame before and the bands below
   Target:=fBandLogEnergies[Channel][Band];
   OldEnergy:=Max(-9.0,fOldBandEnergies[Channel][Band]);
   Residual:=(Target-(Coefficient*OldEnergy))-Previous[Channel];
   Value:=floor(0.5+Residual);
   DecayBound:=Max(-28.0,fOldBandEnergies[Channel][Band])-aMaximumDecay;
   if (Value<0) and (Target<DecayBound) then begin
    inc(Value,trunc(DecayBound-Target));
    if Value>0 then begin
     Value:=0;
    end;
   end;
   Value0:=Value;

   // Less where the bits run short
   Tell:=fRangeEncoder.Tell;
   BitsLeft:=(aBudget-Tell)-((3*fChannels)*(fEnd-Band));
   if (Band<>0) and (BitsLeft<30) then begin
    if BitsLeft<24 then begin
     Value:=Min(1,Value);
    end;
    if BitsLeft<16 then begin
     Value:=Max(-1,Value);
    end;
   end;

   // The Laplace model: zero, then each magnitude negative before positive with a probability that decays
   // geometrically, and beyond that one step of 1/32768 each as far as the range reaches
   if (aBudget-Tell)>=15 then begin
    Model:=2*Min(Band,20);
    Low:=0;
    Size:=PasLLMOpusCELTProbabilityModels[CELTFrameLM,aIntra][Model] shl 7;
    if Value<>0 then begin
     if Value<0 then begin
      Sign:=-1;
     end else begin
      Sign:=0;
     end;
     MaximumIndex:=(Value+Sign) xor Sign;
     Low:=Size;
     Size:=PasLLMOpusCELTLaplaceFrequency1(Size,PasLLMOpusCELTProbabilityModels[CELTFrameLM,aIntra][Model+1] shl 6);
     Index:=1;
     while (Size>0) and (Index<MaximumIndex) do begin
      Size:=Size*2;
      inc(Low,Size+(2*PasLLMOpusCELTLaplaceMinimum));
      Size:=(Size*(PasLLMOpusCELTProbabilityModels[CELTFrameLM,aIntra][Model+1] shl 6)) shr 15;
      inc(Index);
     end;
     if Size=0 then begin
      Beyond:=((32768-Low)-Sign) shr 1;
      Beyond:=Min(MaximumIndex-Index,Beyond-1);
      inc(Low,(((2*Beyond)+1)+Sign)*PasLLMOpusCELTLaplaceMinimum);
      Size:=Min(PasLLMOpusCELTLaplaceMinimum,32768-Low);
      Value:=((Index+Beyond)+Sign) xor Sign;
     end else begin
      inc(Size,PasLLMOpusCELTLaplaceMinimum);
      if Sign=0 then begin
       inc(Low,Size);
      end;
     end;
    end;
    fRangeEncoder.EncodeBinary(Low,Low+Size,15);
   end else if (aBudget-Tell)>=2 then begin
    Value:=Max(-1,Min(Value,1));
    fRangeEncoder.EncodeICDF((2*Value) xor (-Ord(Value<0)),PasLLMOpusCELTSmallEnergyICDF,2);
   end else if (aBudget-Tell)>=1 then begin
    Value:=Min(0,Value);
    fRangeEncoder.EncodeBitLogP(Value<>0,1);
   end else begin
    Value:=-1;
   end;

   // The energy as the decoder has it now
   fEnergyErrors[Channel][Band]:=Residual-Value;
   inc(result,abs(Value0-Value));
   Quantized:=Value;
   fOldBandEnergies[Channel][Band]:=((Coefficient*OldEnergy)+Previous[Channel])+Quantized;
   Previous[Channel]:=(Previous[Channel]+Quantized)-(Beta*Quantized);

  end;
 end;

end;

// The coarse energy coded both ways where there is room for the flag, the cheaper kept
procedure TPasLLMOpusCELTEncoder.EncodeCoarseEnergy(const aBudget,aFrameBytes:TPasLLMInt32);
var Start:TPasLLMOpusRangeEncoderState;
    Saved:TPasLLMOpusCELTChannelBandValues;
    MaximumDecay:TPasLLMDouble;
    BadnessIntra,BadnessInter,BitsIntra,BitsInter,TellStart:TPasLLMInt32;
begin

 // Inter only where the flag does not fit
 MaximumDecay:=Min(16.0,0.125*aFrameBytes);
 if (fRangeEncoder.Tell+3)>aBudget then begin
  EncodeCoarseEnergyPass(false,aBudget,MaximumDecay);
  exit;
 end;

 // Intra and inter from the same state of the coder and of the energies
 Start:=fRangeEncoder.State;
 Saved:=fOldBandEnergies;
 TellStart:=fRangeEncoder.TellFrac;
 BadnessIntra:=EncodeCoarseEnergyPass(true,aBudget,MaximumDecay);
 BitsIntra:=fRangeEncoder.TellFrac-TellStart;
 fRangeEncoder.State:=Start;
 fOldBandEnergies:=Saved;
 BadnessInter:=EncodeCoarseEnergyPass(false,aBudget,MaximumDecay);
 BitsInter:=fRangeEncoder.TellFrac-TellStart;

 // Intra coded again where it was the better one
 if (BadnessIntra<BadnessInter) or ((BadnessIntra=BadnessInter) and (BitsIntra<BitsInter)) then begin
  fRangeEncoder.State:=Start;
  fOldBandEnergies:=Saved;
  EncodeCoarseEnergyPass(true,aBudget,MaximumDecay);
 end;

end;

// The time-frequency resolution of each band (section 5.3.6): the sum of the magnitudes of its shapes as they are and
// as the change of the other flag would make them (two levels of Haar transforms between neighboring bins in a long
// block, three across the eight blocks of a transient), the sparser the better, the other flag a little penalized;
// chosen over all bands together, a change between neighboring bands costing as much as a little more sparseness, by
// the algorithm of Viterbi. A periodic frame, one with the pitch pre-filter, keeps its resolution: there the sums
// mistake the leakage of tones for a sparseness in time
procedure TPasLLMOpusCELTEncoder.AnalyzeTF(const aTransient:boolean);
const Penalty=1.04;
      SwitchCost=1.0;
var Band,Channel,Width,Index,Level,State,Natural:TPasLLMInt32;
    Sums:array[0..1] of TPasLLMDouble;
    Costs:array[0..1] of TPasLLMDouble;
    NewCosts:array[0..1] of TPasLLMDouble;
    Paths:array[0..1] of TPasLLMOpusCELTBandIntegers;
    Work:PPasLLMOpusCELTDoubleArray;
    Stay,Switch:TPasLLMDouble;
begin

 // The costs of both resolutions over the bands
 FillChar(Paths,SizeOf(Paths),0);
 Natural:=Ord(aTransient);
 Work:=@fReordered[0];
 Costs[0]:=0.0;
 Costs[1]:=0.0;
 for Band:=0 to fEnd-1 do begin

  // The sums of the magnitudes as the shapes are and with the other resolution
  Width:=CELTBlocks*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]);
  Sums[0]:=0.0;
  Sums[1]:=0.0;
  for Channel:=0 to fChannels-1 do begin
   for Index:=0 to Width-1 do begin
    Work^[Index]:=fShapes[Channel][(CELTBlocks*PasLLMOpusCELTBandEdges[Band])+Index];
    Sums[Natural]:=Sums[Natural]+abs(Work^[Index]);
   end;
   if aTransient then begin
    for Level:=0 to 2 do begin
     PasLLMOpusCELTHaar1(Work,Width shr Level,1 shl Level);
    end;
   end else begin
    PasLLMOpusCELTHaar1(Work,Width,1);
    PasLLMOpusCELTHaar1(Work,Width shr 1,2);
   end;
   for Index:=0 to Width-1 do begin
    Sums[1-Natural]:=Sums[1-Natural]+abs(Work^[Index]);
   end;
  end;
  Sums[1-Natural]:=Sums[1-Natural]*Penalty;

  // The step of the algorithm of Viterbi
  for State:=0 to 1 do begin
   if Band=0 then begin
    if State=0 then begin
     NewCosts[State]:=Sums[State];
    end else begin
     NewCosts[State]:=Sums[State]+SwitchCost;
    end;
    Paths[State][Band]:=State;
   end else begin
    Stay:=Costs[State];
    Switch:=Costs[1-State]+SwitchCost;
    if Stay<=Switch then begin
     NewCosts[State]:=Stay+Sums[State];
     Paths[State][Band]:=State;
    end else begin
     NewCosts[State]:=Switch+Sums[State];
     Paths[State][Band]:=1-State;
    end;
   end;
  end;
  Costs[0]:=NewCosts[0];
  Costs[1]:=NewCosts[1];

 end;

 // Back along the cheaper path
 if Costs[0]<=Costs[1] then begin
  State:=0;
 end else begin
  State:=1;
 end;
 for Band:=fEnd-1 downto 0 do begin
  fTFResolutions[Band]:=State;
  State:=Paths[State][Band];
 end;
 for Band:=fEnd to CountBands-1 do begin
  fTFResolutions[Band]:=0;
 end;

end;

// The flags of the time-frequency resolution of the bands, each relative to the one before, and tf_select where it
// makes a difference; fTFResolutions goes in as the flags and comes out as the changes
procedure TPasLLMOpusCELTEncoder.EncodeTF(const aTransient:boolean;const aBudget:TPasLLMInt32);
var Band,Current,Changed,LogP,Budget,Tell,Select,Base:TPasLLMInt32;
    SelectReserved:boolean;
begin

 // The budget with the room for tf_select
 Budget:=aBudget;
 Tell:=fRangeEncoder.Tell;
 if aTransient then begin
  LogP:=2;
  Base:=4;
 end else begin
  LogP:=4;
  Base:=0;
 end;
 SelectReserved:=((Tell+LogP)+1)<=Budget;
 if SelectReserved then begin
  dec(Budget);
 end;

 // The flags while they fit
 Current:=0;
 Changed:=0;
 for Band:=0 to fEnd-1 do begin
  if (Tell+LogP)<=Budget then begin
   fRangeEncoder.EncodeBitLogP((fTFResolutions[Band] xor Current)<>0,LogP);
   Tell:=fRangeEncoder.Tell;
   Current:=fTFResolutions[Band];
   Changed:=Changed or Current;
  end else begin
   fTFResolutions[Band]:=Current;
  end;
  if aTransient then begin
   LogP:=4;
  end else begin
   LogP:=5;
  end;
 end;

 // The tf_select flag and the changes of the resolution
 Select:=0;
 if SelectReserved and
    (PasLLMOpusCELTTFSelectTable[CELTFrameLM,Base+Changed]<>PasLLMOpusCELTTFSelectTable[CELTFrameLM,(Base+2)+Changed]) then begin
  fRangeEncoder.EncodeBitLogP(Select<>0,1);
 end;
 for Band:=0 to fEnd-1 do begin
  fTFResolutions[Band]:=PasLLMOpusCELTTFSelectTable[CELTFrameLM,(Base+(2*Select))+fTFResolutions[Band]];
 end;

end;

// The spreading by how many of the bins of each band wider than eight are small next to its mean (section 5.3.7):
// the more, the more tonal the band and the less it is spread; averaged over the frames and held back from changing
function TPasLLMOpusCELTEncoder.SpreadingDecision:TPasLLMInt32;
var Channel,Band,Index,Width,Sum,Count,Small0,Small1,Small2:TPasLLMInt32;
    Scaled:TPasLLMDouble;
begin

 // No spreading where even the last band is too narrow
 if (CELTBlocks*(PasLLMOpusCELTBandEdges[fEnd]-PasLLMOpusCELTBandEdges[fEnd-1]))<=8 then begin
  result:=PasLLMOpusCELTSpreadNone;
  exit;
 end;

 // The counts of the small bins over the bands wider than eight
 Sum:=0;
 Count:=0;
 for Channel:=0 to fChannels-1 do begin
  for Band:=0 to fEnd-1 do begin
   Width:=CELTBlocks*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]);
   if Width<=8 then begin
    continue;
   end;
   Small0:=0;
   Small1:=0;
   Small2:=0;
   for Index:=CELTBlocks*PasLLMOpusCELTBandEdges[Band] to (CELTBlocks*PasLLMOpusCELTBandEdges[Band+1])-1 do begin
    Scaled:=sqr(fShapes[Channel][Index])*Width;
    if Scaled<0.25 then begin
     inc(Small0);
    end;
    if Scaled<0.0625 then begin
     inc(Small1);
    end;
    if Scaled<0.015625 then begin
     inc(Small2);
    end;
   end;
   inc(Sum,(Ord((2*Small2)>=Width)+Ord((2*Small1)>=Width))+Ord((2*Small0)>=Width));
   inc(Count);
  end;
 end;

 // Averaged over the frames, held back from changing, and the decision
 Sum:=(Sum shl 8) div Max(1,Count);
 Sum:=(Sum+fSpreadAverage) shr 1;
 fSpreadAverage:=Sum;
 Sum:=(((3*Sum)+(((3-fLastSpread) shl 7)+64))+2) shr 2;
 if Sum<80 then begin
  result:=PasLLMOpusCELTSpreadAggressive;
 end else if Sum<256 then begin
  result:=PasLLMOpusCELTSpreadNormal;
 end else if Sum<384 then begin
  result:=PasLLMOpusCELTSpreadLight;
 end else begin
  result:=PasLLMOpusCELTSpreadNone;
 end;

end;

// The trim (section 5.3.4.2): 5, less at low rates, up to 2 more for a spectrum falling towards the heights and up to
// 2 less for one rising. The lowering for two channels much alike that the section allows measured worse here and is
// left out. The ramp between 64 and 80 kbit/s is computed in single precision
function TPasLLMOpusCELTEncoder.TrimAnalysis(const aBitRate:TPasLLMInt32):TPasLLMInt32;
var Trim,Tilt:TPasLLMDouble;
    Ramp:TPasLLMFloat;
    Band,Channel:TPasLLMInt32;
begin

 // The trim by the rate
 if aBitRate<64000 then begin
  Trim:=4.0;
 end else if aBitRate<80000 then begin
  Ramp:=(aBitRate-64000)/16000.0;
  Ramp:=4.0+Ramp;
  Trim:=Ramp;
 end else begin
  Trim:=5.0;
 end;

 // The tilt of the spectrum
 Tilt:=0.0;
 for Channel:=0 to fChannels-1 do begin
  for Band:=0 to fEnd-2 do begin
   Tilt:=Tilt+(fBandLogEnergies[Channel][Band]*((2+(2*Band))-fEnd));
  end;
 end;
 Tilt:=Tilt/(fChannels*(fEnd-1));
 Trim:=Trim-Max(-2.0,Min(2.0,(Tilt+1.0)/6.0));
 result:=Max(0,Min(10,floor(Trim+0.5)));

end;

// Left and right coded apart where the sum of the magnitudes of mid and side over the first 13 bands, allowed the
// extra degree of freedom of each band, exceeds that of left and right (section 5.3.5) by more than a twentieth
function TPasLLMOpusCELTEncoder.DualStereoAnalysis:boolean;
var Index,Bins:TPasLLMInt32;
    SumLR,SumMS,Left,Right:TPasLLMDouble;
begin
 SumLR:=0.0;
 SumMS:=0.0;
 Bins:=CELTBlocks*PasLLMOpusCELTBandEdges[13];
 for Index:=0 to Bins-1 do begin
  Left:=fShapes[0][Index];
  Right:=fShapes[1][Index];
  SumLR:=(SumLR+abs(Left))+abs(Right);
  SumMS:=(SumMS+abs(Left+Right))+abs(Left-Right);
 end;
 SumMS:=SumMS*0.707107;
 result:=((Bins+13)*SumMS)>((1.05*Bins)*SumLR);
end;

// The first band coded as intensity by the bit rate less 80 bits a frame (table 66)
function TPasLLMOpusCELTEncoder.IntensityOfRate(const aBitRate:TPasLLMInt32):TPasLLMInt32;
var Rate:TPasLLMInt32;
begin
 Rate:=(aBitRate-4000) div 1000;
 if Rate<35 then begin
  result:=8;
 end else if Rate<50 then begin
  result:=12;
 end else if Rate<68 then begin
  result:=16;
 end else if Rate<84 then begin
  result:=18;
 end else if Rate<102 then begin
  result:=19;
 end else if Rate<130 then begin
  result:=20;
 end else begin
  result:=CountBands;
 end;
 result:=Min(result,fEnd);
end;

// The median of up to five values
function CELTMedian(const aValues:array of TPasLLMDouble):TPasLLMDouble;
var Sorted:TPasLLMOpusCELTBandValues;
    Count,Index,Other:TPasLLMInt32;
    Value:TPasLLMDouble;
begin
 FillChar(Sorted,SizeOf(Sorted),0);
 Count:=length(aValues);
 for Index:=0 to Count-1 do begin
  Sorted[Index]:=aValues[Index];
 end;
 for Index:=1 to Count-1 do begin
  Value:=Sorted[Index];
  Other:=Index;
  while (Other>0) and (Sorted[Other-1]>Value) do begin
   Sorted[Other]:=Sorted[Other-1];
   dec(Other);
  end;
  Sorted[Other]:=Value;
 end;
 result:=Sorted[Count shr 1];
end;

// Boosts (section 5.3.4.1) for the bands that stand out of the spectrum. Under the loudest channel's log energy of the
// bands lies a floor that rises by at most 1.5 a band and falls by at most 2, held up to the median of the five bands
// around less one, so that a band is a peak only against its neighborhood. What a band stands above it beyond one
// (6 dB), at most 4 (24 dB), earns it a bit a bin for each step of 6 dB, in whole boosts; all boosts together take at
// most half the frame, and none below 24 kbit/s a channel
procedure TPasLLMOpusCELTEncoder.DynamicAllocation(const aBitRate,aFrameBytes:TPasLLMInt32);
var Band,Channel,Width,Quanta,Budget,Bits:TPasLLMInt32;
    Energy,Floors:TPasLLMOpusCELTBandValues;
    Excess,Median:TPasLLMDouble;
begin

 // No boosts at low rates
 for Band:=0 to CountBands-1 do begin
  fOffsets[Band]:=0;
 end;
 if aBitRate<(24000*fChannels) then begin
  exit;
 end;

 // The log energy of the loudest channel
 FillChar(Energy,SizeOf(Energy),0);
 for Band:=0 to fEnd-1 do begin
  Energy[Band]:=fBandLogEnergies[0][Band]+PasLLMOpusCELTEnergyMeans[Band];
  for Channel:=1 to fChannels-1 do begin
   Energy[Band]:=Max(Energy[Band],fBandLogEnergies[Channel][Band]+PasLLMOpusCELTEnergyMeans[Band]);
  end;
 end;

 // The floor under it, held up to the medians of the neighborhoods
 Floors[0]:=Energy[0];
 for Band:=1 to fEnd-1 do begin
  Floors[Band]:=Min(Energy[Band],Floors[Band-1]+1.5);
 end;
 for Band:=fEnd-2 downto 0 do begin
  Floors[Band]:=Min(Floors[Band],Floors[Band+1]+2.0);
 end;
 for Band:=0 to fEnd-1 do begin
  if Band<2 then begin
   Median:=CELTMedian([Energy[0],Energy[1],Energy[2]]);
  end else if Band>=(fEnd-2) then begin
   Median:=CELTMedian([Energy[fEnd-3],Energy[fEnd-2],Energy[fEnd-1]]);
  end else begin
   Median:=CELTMedian([Energy[Band-2],Energy[Band-1],Energy[Band],Energy[Band+1],Energy[Band+2]]);
  end;
  Floors[Band]:=Max(Floors[Band],Median-1.0);
 end;

 // The boosts of the peaks within half the frame
 Budget:=((aFrameBytes*8) shl PasLLMOpusCELTBitResolution) shr 1;
 for Band:=0 to fEnd-1 do begin
  Excess:=Min(4.0,(Energy[Band]-Floors[Band])-1.0);
  if Excess>0.0 then begin
   Width:=(fChannels*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band])) shl CELTFrameLM;
   Quanta:=Min(Width shl PasLLMOpusCELTBitResolution,Max(6 shl PasLLMOpusCELTBitResolution,Width));
   Bits:=Min(trunc((Excess*Width)*(1 shl PasLLMOpusCELTBitResolution)),Budget);
   fOffsets[Band]:=Bits div Quanta;
   dec(Budget,fOffsets[Band]*Quanta);
  end;
 end;

end;

// The bit allocation of section 4.3.3 as the decoder computes it, given the boosts (fOffsets, in eighths of a bit),
// the caps, the trim and the total in eighths; the skip, intensity and dual stereo symbols are coded on the way. It
// leaves the bits of the shapes in fPulses, the fine bits in fFineQuant, their priorities in fFinePriority and returns
// the count of the bands coded
function TPasLLMOpusCELTEncoder.ComputeAllocation(const aTrim:TPasLLMInt32;var aIntensity:TPasLLMInt32;var aDualStereo:boolean;
                                                  const aTotal:TPasLLMInt32;out aBalance:TPasLLMInt32):TPasLLMInt32;
var Allocation:TPasLLMOpusCELTAllocation;
begin
 Allocation.StartBand:=0;
 Allocation.EndBand:=fEnd;
 Allocation.Channels:=fChannels;
 Allocation.LM:=CELTFrameLM;
 Allocation.Trim:=aTrim;
 Allocation.Total:=aTotal;
 Allocation.Offsets:=fOffsets;
 Allocation.Caps:=fCaps;
 Allocation.PreviousCodedBands:=fLastCodedBands;
 Allocation.SignalBandwidth:=fEnd-1;
 Allocation.Intensity:=aIntensity;
 Allocation.DualStereo:=aDualStereo;
 PasLLMOpusCELTComputeAllocation(Allocation,fRangeEncoder,nil);
 fPulses:=Allocation.Pulses;
 fFineQuant:=Allocation.FineQuant;
 fFinePriority:=Allocation.FinePriority;
 aIntensity:=Allocation.Intensity;
 aDualStereo:=Allocation.DualStereo;
 aBalance:=Allocation.Balance;
 result:=Allocation.CodedBands;
end;

// The fine energy in raw bits, the error of each band rounded to its fine steps
procedure TPasLLMOpusCELTEncoder.EncodeFineEnergy;
var Band,Channel,Steps,Value:TPasLLMInt32;
    Offset:TPasLLMDouble;
begin
 for Band:=0 to fEnd-1 do begin
  if fFineQuant[Band]<=0 then begin
   continue;
  end;
  Steps:=1 shl fFineQuant[Band];
  for Channel:=0 to fChannels-1 do begin
   Value:=floor((fEnergyErrors[Channel][Band]+0.5)*Steps);
   Value:=Max(0,Min(Steps-1,Value));
   fRangeEncoder.EncodeBits(Value,fFineQuant[Band]);
   Offset:=((Value+0.5)/Steps)-0.5;
   fOldBandEnergies[Channel][Band]:=fOldBandEnergies[Channel][Band]+Offset;
   fEnergyErrors[Channel][Band]:=fEnergyErrors[Channel][Band]-Offset;
  end;
 end;
end;

// The bits left at the end, one more fine bit a band and channel, first for the bands of priority zero
procedure TPasLLMOpusCELTEncoder.EncodeFinalEnergy(const aBitsLeft:TPasLLMInt32);
var Priority,Band,Channel,BitsLeft,Value:TPasLLMInt32;
    Offset:TPasLLMDouble;
begin
 BitsLeft:=aBitsLeft;
 for Priority:=0 to 1 do begin
  Band:=0;
  while (Band<fEnd) and (BitsLeft>=fChannels) do begin
   if (fFineQuant[Band]<PasLLMOpusCELTMaximumFineBits) and (fFinePriority[Band]=Priority) then begin
    for Channel:=0 to fChannels-1 do begin
     if fEnergyErrors[Channel][Band]<0.0 then begin
      Value:=0;
     end else begin
      Value:=1;
     end;
     fRangeEncoder.EncodeBits(Value,1);
     Offset:=(Value-0.5)/(1 shl (fFineQuant[Band]+1));
     fOldBandEnergies[Channel][Band]:=fOldBandEnergies[Channel][Band]+Offset;
     fEnergyErrors[Channel][Band]:=fEnergyErrors[Channel][Band]-Offset;
     dec(BitsLeft);
    end;
   end;
   inc(Band);
  end;
 end;
end;

// The shapes of all bands (section 4.3.4), the bits of each from its allocation and the balance carried
procedure TPasLLMOpusCELTEncoder.QuantizeAllBands(const aShortBlocks,aDualStereo:boolean;const aIntensity,aTotalBits,aBalance,aCodedBands:TPasLLMInt32);
var Blocks,Band,Width,Bits,Tell,Balance,CurrentBalance,Remaining:TPasLLMInt32;
    DualStereo:boolean;
    ShapeX,ShapeY:PPasLLMOpusCELTDoubleArray;
begin

 // The blocks of the frame and the state of the shapes
 if aShortBlocks then begin
  Blocks:=CELTBlocks;
 end else begin
  Blocks:=1;
 end;
 Balance:=aBalance;
 DualStereo:=aDualStereo;
 fIntensity:=aIntensity;
 fAvoidSplitNoise:=Blocks>1;

 // The bands
 for Band:=0 to fEnd-1 do begin

  // The shapes of the band and its bits
  fBand:=Band;
  ShapeX:=@fShapes[0][CELTBlocks*PasLLMOpusCELTBandEdges[Band]];
  if fChannels=2 then begin
   ShapeY:=@fShapes[1][CELTBlocks*PasLLMOpusCELTBandEdges[Band]];
  end else begin
   ShapeY:=nil;
  end;
  Width:=CELTBlocks*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]);
  Tell:=fRangeEncoder.TellFrac;
  if Band<>0 then begin
   dec(Balance,Tell);
  end;
  Remaining:=(aTotalBits-Tell)-1;
  fRemainingBits:=Remaining;
  if Band<=(aCodedBands-1) then begin
   CurrentBalance:=Balance div Min(3,aCodedBands-Band);
   Bits:=Max(0,Min(16383,Min(Remaining+1,fPulses[Band]+CurrentBalance)));
  end else begin
   Bits:=0;
  end;
  fTFChange:=fTFResolutions[Band];

  // Dual stereo up to the intensity band, mid and side, or the one channel
  if DualStereo and (Band=aIntensity) then begin
   DualStereo:=false;
  end;
  if DualStereo then begin
   QuantizeBand(ShapeX,Width,Bits div 2,Blocks);
   QuantizeBand(ShapeY,Width,Bits div 2,Blocks);
  end else if assigned(ShapeY) then begin
   QuantizeBandStereo(ShapeX,ShapeY,Width,Bits,Blocks);
  end else begin
   QuantizeBand(ShapeX,Width,Bits,Blocks);
  end;
  inc(Balance,fPulses[Band]+Tell);
  fAvoidSplitNoise:=false;

 end;

end;

// One band of one channel: its time-frequency resolution changed by Haar transforms, the blocks of a transient put one
// after the other, then coded as a partition
procedure TPasLLMOpusCELTEncoder.QuantizeBand(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32);
var Blocks,BlockLength,Recombine,Level,Change:TPasLLMInt32;
    LongBlocks:boolean;
begin

 // A band of one bin: its sign
 if aN=1 then begin
  if fRemainingBits>=(1 shl PasLLMOpusCELTBitResolution) then begin
   fRangeEncoder.EncodeBits(Ord(aX^[0]<0.0),1);
   dec(fRemainingBits,1 shl PasLLMOpusCELTBitResolution);
  end;
  exit;
 end;

 // The frequency resolution raised, then the time resolution
 Change:=fTFChange;
 LongBlocks:=aBlocks=1;
 Blocks:=aBlocks;
 BlockLength:=aN div Blocks;
 Recombine:=Max(Change,0);
 for Level:=0 to Recombine-1 do begin
  PasLLMOpusCELTHaar1(aX,aN shr Level,1 shl Level);
 end;
 Blocks:=Blocks shr Recombine;
 BlockLength:=BlockLength shl Recombine;
 while ((BlockLength and 1)=0) and (Change<0) do begin
  PasLLMOpusCELTHaar1(aX,BlockLength,Blocks);
  Blocks:=Blocks shl 1;
  BlockLength:=BlockLength shr 1;
  inc(Change);
 end;

 // The samples in the order of time, then the partition
 if Blocks>1 then begin
  PasLLMOpusCELTDeinterleave(aX,@fReordered[0],BlockLength shr Recombine,Blocks shl Recombine,LongBlocks);
 end;
 QuantizePartition(aX,aN,aBits,Blocks,CELTFrameLM);

end;

// One band of two channels: the angle between them, then mid and side, the one with more bits first
procedure TPasLLMOpusCELTEncoder.QuantizeBandStereo(const aX,aY:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32);
var Bits,Theta,Delta,QAlloc,MidBits,SideBits,Rebalance:TPasLLMInt32;
begin

 // The angle and the split of the bits
 Bits:=aBits;
 Theta:=ComputeTheta(aX,aY,aN,Bits,aBlocks,CELTFrameLM,true,Delta,QAlloc);
 MidBits:=Max(0,Min(Bits,(Bits-Delta) div 2));
 SideBits:=Bits-MidBits;
 dec(fRemainingBits,QAlloc);
 Rebalance:=fRemainingBits;

 // Mid and side, what the first leaves over going to the second
 if MidBits>=SideBits then begin
  QuantizeBand(aX,aN,MidBits,aBlocks);
  Rebalance:=MidBits-(Rebalance-fRemainingBits);
  if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>0) then begin
   inc(SideBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
  end;
  QuantizeBand(aY,aN,SideBits,aBlocks);
 end else begin
  QuantizeBand(aY,aN,SideBits,aBlocks);
  Rebalance:=SideBits-(Rebalance-fRemainingBits);
  if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>16384) then begin
   inc(MidBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
  end;
  QuantizeBand(aX,aN,MidBits,aBlocks);
 end;

end;

// A partition: split in two halves with their angle coded where its bits exceed what one codebook can take, otherwise
// the pulses its bits allow
procedure TPasLLMOpusCELTEncoder.QuantizePartition(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks,aLM:TPasLLMInt32);
var Cache:PPasLLMOpusCELTByteArray;
    Half,LM,Blocks,Bits,Theta,Delta,QAlloc,MidBits,SideBits,Rebalance,Pulses,CurrentBits:TPasLLMInt32;
    SecondHalf:PPasLLMOpusCELTDoubleArray;
begin
 Cache:=@PasLLMOpusCELTCacheBits[PasLLMOpusCELTCacheIndices[aLM+1,fBand]];
 if (aLM<>-1) and (aBits>(Cache^[Cache^[0]]+12)) and (aN>2) then begin

  // The split: the angle and the bits of the halves
  Half:=aN shr 1;
  SecondHalf:=@aX^[Half];
  LM:=aLM-1;
  Blocks:=(aBlocks+1) shr 1;
  Bits:=aBits;
  Theta:=ComputeTheta(aX,SecondHalf,Half,Bits,aBlocks,LM,false,Delta,QAlloc);
  if (aBlocks>1) and ((Theta and $3fff)<>0) then begin
   if Theta>8192 then begin
    dec(Delta,PasLLMAudioShiftRight32(Delta,4-LM));
   end else begin
    Delta:=Min(0,Delta+((Half shl PasLLMOpusCELTBitResolution) shr (5-LM)));
   end;
  end;
  MidBits:=Max(0,Min(Bits,(Bits-Delta) div 2));
  SideBits:=Bits-MidBits;
  dec(fRemainingBits,QAlloc);
  Rebalance:=fRemainingBits;

  // The halves, what the first leaves over going to the second
  if MidBits>=SideBits then begin
   QuantizePartition(aX,Half,MidBits,Blocks,LM);
   Rebalance:=MidBits-(Rebalance-fRemainingBits);
   if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>0) then begin
    inc(SideBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
   end;
   QuantizePartition(SecondHalf,Half,SideBits,Blocks,LM);
  end else begin
   QuantizePartition(SecondHalf,Half,SideBits,Blocks,LM);
   Rebalance:=SideBits-(Rebalance-fRemainingBits);
   if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>16384) then begin
    inc(MidBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
   end;
   QuantizePartition(aX,Half,MidBits,Blocks,LM);
  end;

 end else begin

  // The pulses the bits allow, fewer where the bits left would run out
  Pulses:=PasLLMOpusCELTBitsToPulses(fBand,aLM,aBits);
  CurrentBits:=PasLLMOpusCELTPulsesToBits(fBand,aLM,Pulses);
  dec(fRemainingBits,CurrentBits);
  while (fRemainingBits<0) and (Pulses>0) do begin
   inc(fRemainingBits,CurrentBits);
   dec(Pulses);
   CurrentBits:=PasLLMOpusCELTPulsesToBits(fBand,aLM,Pulses);
   dec(fRemainingBits,CurrentBits);
  end;
  if Pulses<>0 then begin
   AlgebraicQuantize(aX,aN,PasLLMOpusCELTGetPulses(Pulses),aBlocks);
  end;

 end;
end;

// The angle between the two halves of a split or the two channels of a band, quantized to the steps its bits allow
// and coded: uniformly for a split of blocks in time or a stereo band of two bins, with a step for stereo, with a
// triangle otherwise. A stereo band is turned into mid and side, or into its intensity. The bits of the angle come off
// aBits; the angle in 1/16384 of pi/2 is returned with the bias of the bits towards mid or side
function TPasLLMOpusCELTEncoder.ComputeTheta(const aX,aY:PPasLLMOpusCELTDoubleArray;const aN:TPasLLMInt32;var aBits:TPasLLMInt32;
                                             const aBlocks0,aLM:TPasLLMInt32;const aStereo:boolean;out aDelta,aQAlloc:TPasLLMInt32):TPasLLMInt32;
var PulseCap,Offset,Steps,Theta,Tell,Unquantized,Middle,Side,Index,Total,Low,High,Half:TPasLLMInt32;
    MidEnergy,SideEnergy,Left,Right,Norm,FactorLeft,FactorRight,Mid,Difference:TPasLLMDouble;
    Invert:boolean;
begin

 // The steps of the angle the bits allow
 PulseCap:=PasLLMOpusCELTLogN[fBand]+(aLM*(1 shl PasLLMOpusCELTBitResolution));
 if aStereo and (aN=2) then begin
  Offset:=PasLLMAudioShiftRight32(PulseCap,1)-PasLLMOpusCELTQThetaOffsetTwoPhase;
 end else begin
  Offset:=PasLLMAudioShiftRight32(PulseCap,1)-PasLLMOpusCELTQThetaOffset;
 end;
 Steps:=PasLLMOpusCELTComputeQN(aN,aBits,Offset,PulseCap,aStereo);
 if aStereo and (fBand>=fIntensity) then begin
  Steps:=1;
 end;

 // The angle from the energies of mid and side, or of the two halves
 MidEnergy:=PasLLMOpusCELTEpsilon;
 SideEnergy:=PasLLMOpusCELTEpsilon;
 if aStereo then begin
  for Index:=0 to aN-1 do begin
   MidEnergy:=MidEnergy+sqr(aX^[Index]+aY^[Index]);
   SideEnergy:=SideEnergy+sqr(aX^[Index]-aY^[Index]);
  end;
 end else begin
  for Index:=0 to aN-1 do begin
   MidEnergy:=MidEnergy+sqr(aX^[Index]);
   SideEnergy:=SideEnergy+sqr(aY^[Index]);
  end;
 end;
 Theta:=floor(0.5+(((16384.0*2.0)/pi)*ArcTan2(sqrt(SideEnergy),sqrt(MidEnergy))));
 Theta:=Max(0,Min(16384,Theta));

 // The angle quantized and coded, the channels turned into mid and side or their intensity
 Tell:=fRangeEncoder.TellFrac;
 Invert:=false;
 if Steps<>1 then begin

  // The quantized angle, at an end where a split of a transient would only add noise
  Theta:=((Theta*Steps)+8192) shr 14;
  if (not aStereo) and fAvoidSplitNoise and (Theta>0) and (Theta<Steps) then begin
   Unquantized:=(Theta*16384) div Steps;
   Middle:=PasLLMOpusCELTBitExactCos(Unquantized);
   Side:=PasLLMOpusCELTBitExactCos(16384-Unquantized);
   aDelta:=PasLLMOpusCELTFracMul16((aN-1) shl 7,PasLLMOpusCELTBitExactLog2Tan(Side,Middle));
   if aDelta>aBits then begin
    Theta:=Steps;
   end else if aDelta<(-aBits) then begin
    Theta:=0;
   end;
  end;

  // A step for stereo, uniform for a split of blocks in time, a triangle otherwise
  if aStereo and (aN>2) then begin
   Half:=Steps div 2;
   Total:=(3*(Half+1))+Half;
   if Theta<=Half then begin
    Low:=3*Theta;
    High:=3*(Theta+1);
   end else begin
    Low:=((Theta-1)-Half)+((Half+1)*3);
    High:=(Theta-Half)+((Half+1)*3);
   end;
   fRangeEncoder.Encode(Low,High,Total);
  end else if (aBlocks0>1) or aStereo then begin
   fRangeEncoder.EncodeUInt(Theta,Steps+1);
  end else begin
   Half:=Steps shr 1;
   Total:=(Half+1)*(Half+1);
   if Theta<=Half then begin
    Low:=(Theta*(Theta+1)) shr 1;
    High:=(Low+Theta)+1;
   end else begin
    Low:=Total-((((Steps+1)-Theta)*((Steps+2)-Theta)) shr 1);
    High:=Low+((Steps+1)-Theta);
   end;
   fRangeEncoder.Encode(Low,High,Total);
  end;
  Theta:=(Theta*16384) div Steps;

  // A stereo band turned into its intensity or into mid and side
  if aStereo then begin
   if Theta=0 then begin
    Left:=fBandEnergies[0][fBand];
    Right:=fBandEnergies[1][fBand];
    Norm:=PasLLMOpusCELTEpsilon+sqrt((PasLLMOpusCELTEpsilon+sqr(Left))+sqr(Right));
    FactorLeft:=Left/Norm;
    FactorRight:=Right/Norm;
    for Index:=0 to aN-1 do begin
     aX^[Index]:=(FactorLeft*aX^[Index])+(FactorRight*aY^[Index]);
    end;
   end else begin
    for Index:=0 to aN-1 do begin
     Mid:=0.70710678118654752*aX^[Index];
     Difference:=0.70710678118654752*aY^[Index];
     aX^[Index]:=Mid+Difference;
     aY^[Index]:=Difference-Mid;
    end;
   end;
  end;

 end else if aStereo then begin

  // Intensity stereo with the inversion of the phase where the channels are rather opposite
  Invert:=Theta>8192;
  if Invert then begin
   for Index:=0 to aN-1 do begin
    aY^[Index]:=-aY^[Index];
   end;
  end;
  Left:=fBandEnergies[0][fBand];
  Right:=fBandEnergies[1][fBand];
  Norm:=PasLLMOpusCELTEpsilon+sqrt((PasLLMOpusCELTEpsilon+sqr(Left))+sqr(Right));
  FactorLeft:=Left/Norm;
  FactorRight:=Right/Norm;
  for Index:=0 to aN-1 do begin
   aX^[Index]:=(FactorLeft*aX^[Index])+(FactorRight*aY^[Index]);
  end;
  if (aBits>(2 shl PasLLMOpusCELTBitResolution)) and (fRemainingBits>(2 shl PasLLMOpusCELTBitResolution)) then begin
   fRangeEncoder.EncodeBitLogP(Invert,2);
  end;
  Theta:=0;

 end else begin
  Theta:=0;
 end;

 // The bits of the angle and the bias of the bits of the halves
 aQAlloc:=fRangeEncoder.TellFrac-Tell;
 dec(aBits,aQAlloc);
 if Theta=0 then begin
  aDelta:=-16384;
 end else if Theta=16384 then begin
  aDelta:=16384;
 end else begin
  Middle:=PasLLMOpusCELTBitExactCos(Theta);
  Side:=PasLLMOpusCELTBitExactCos(16384-Theta);
  aDelta:=PasLLMOpusCELTFracMul16((aN-1) shl 7,PasLLMOpusCELTBitExactLog2Tan(Side,Middle));
 end;
 result:=Theta;

end;

// The pulses of a partition: the shape rotated against the spreading of the decoder, the codeword of aK pulses
// searched and its index coded
procedure TPasLLMOpusCELTEncoder.AlgebraicQuantize(const aX:PPasLLMOpusCELTDoubleArray;const aN,aK,aBlocks:TPasLLMInt32);
begin
 PasLLMOpusCELTExpRotation(aX,aN,1,aBlocks,aK,fSpread);
 SearchPulses(aX,aN,aK);
 EncodePulses(aN,aK);
end;

// The codeword of aK pulses nearest to the direction of aX (section 5.3.8.1): the magnitudes projected onto the
// pyramid of aK-1 pulses where the pulses outnumber half the bins, the rest placed one by one where they raise the
// normalized correlation most
procedure TPasLLMOpusCELTEncoder.SearchPulses(const aX:PPasLLMOpusCELTDoubleArray;const aN,aK:TPasLLMInt32);
var Index,Left,Pulse,Best:TPasLLMInt32;
    Sum,Correlation,Energy,Scale,BestNumerator,BestDenominator,Numerator,Denominator:TPasLLMDouble;
    Pulses:PPasLLMOpusCELTEncoderIntegerArray;
    Magnitudes,Doubled:PPasLLMOpusCELTDoubleArray;
begin

 // The magnitudes and an empty codeword
 Pulses:=@fPulseVector[0];
 Magnitudes:=@fMagnitudes[0];
 Doubled:=@fDoubled[0];
 Sum:=0.0;
 for Index:=0 to aN-1 do begin
  Magnitudes^[Index]:=abs(aX^[Index]);
  Sum:=Sum+Magnitudes^[Index];
  Pulses^[Index]:=0;
  Doubled^[Index]:=0.0;
 end;

 // The projection onto the pyramid of aK-1 pulses where there are many pulses
 Correlation:=0.0;
 Energy:=0.0;
 Left:=aK;
 if aK>(aN shr 1) then begin
  if not (Sum>PasLLMOpusCELTEpsilon) then begin
   Magnitudes^[0]:=1.0;
   for Index:=1 to aN-1 do begin
    Magnitudes^[Index]:=0.0;
   end;
   Sum:=1.0;
  end;
  Scale:=(aK-1)/Sum;
  for Index:=0 to aN-1 do begin
   Pulse:=floor(Scale*Magnitudes^[Index]);
   Pulses^[Index]:=Pulse;
   Energy:=Energy+(Pulse*Pulse);
   Correlation:=Correlation+(Magnitudes^[Index]*Pulse);
   Doubled^[Index]:=2*Pulse;
   dec(Left,Pulse);
  end;
 end;
 if Left>(aN+3) then begin
  inc(Pulses^[0],Left);
  Left:=0;
 end;

 // The rest one by one where the normalized correlation rises most
 for Pulse:=0 to Left-1 do begin
  Energy:=Energy+1.0;
  Best:=0;
  BestNumerator:=sqr(Correlation+Magnitudes^[0]);
  BestDenominator:=Energy+Doubled^[0];
  for Index:=1 to aN-1 do begin
   Numerator:=sqr(Correlation+Magnitudes^[Index]);
   Denominator:=Energy+Doubled^[Index];
   if (BestDenominator*Numerator)>(Denominator*BestNumerator) then begin
    BestDenominator:=Denominator;
    BestNumerator:=Numerator;
    Best:=Index;
   end;
  end;
  Correlation:=Correlation+Magnitudes^[Best];
  Energy:=Energy+Doubled^[Best];
  Doubled^[Best]:=Doubled^[Best]+2.0;
  inc(Pulses^[Best]);
 end;

 // The signs
 for Index:=0 to aN-1 do begin
  if aX^[Index]<0.0 then begin
   Pulses^[Index]:=-Pulses^[Index];
  end;
 end;

end;

// The index of the codeword (section 5.3.8.2), coded as a uniform value of V(N,K)
procedure TPasLLMOpusCELTEncoder.EncodePulses(const aN,aK:TPasLLMInt32);
var Index,Count,Rest:TPasLLMInt32;
    Code:TPasLLMUInt64;
begin
 Code:=0;
 Count:=0;
 for Index:=aN-1 downto 0 do begin
  Rest:=aN-Index;
  if Count>0 then begin
   inc(Code,(PasLLMOpusCELTCodewordCounts[Rest-1,Count-1]+PasLLMOpusCELTCodewordCounts[Rest,Count-1]) shr 1);
  end;
  inc(Count,abs(fPulseVector[Index]));
  if fPulseVector[Index]<0 then begin
   inc(Code,(PasLLMOpusCELTCodewordCounts[Rest-1,Count]+PasLLMOpusCELTCodewordCounts[Rest,Count]) shr 1);
  end;
 end;
 fRangeEncoder.EncodeUInt(TPasLLMUInt32(Code),TPasLLMUInt32(PasLLMOpusCELTCodewordCounts[aN,aK]));
end;

function TPasLLMOpusCELTEncoder.EncodeFrame(const aInput:PPasLLMDouble;const aFrameBytes:TPasLLMInt32;const aOutput:TPasLLMPointer):TPasLLMInt32;
var ChannelCount,FrameBytes,TotalBits,TotalBitsFrac,Tell,Channel,Band,Index,TotalBoost,DynallocLogP,LoopLogP,Width,Quanta,Boost,Count,
    Trim,Bits,AntiCollapseReserve,Balance,CodedBands,Intensity,BitRate,GainIndex,Period,Tapset,Octave:TPasLLMInt32;
    Gain:TPasLLMDouble;
    Silence,Transient,DualStereo,Flag:boolean;
begin

 // The size of the frame, the rate it means and the new samples
 ChannelCount:=fChannels;
 FrameBytes:=Min(Max(aFrameBytes,2),MaximumFrameBytes);
 BitRate:=(FrameBytes*8)*50;
 Preemphasize(PPasLLMOpusCELTDoubleArray(aInput));

 // The pitch pre-filter: none for a transient, for a frame of fewer than 24 bytes a channel and for new samples that
 // are all zero
 Silence:=true;
 for Channel:=0 to ChannelCount-1 do begin
  for Index:=PasLLMOpusCELTCombMaximumPeriod to (PasLLMOpusCELTCombMaximumPeriod+FrameSize)-1 do begin
   if fRaw[Channel][Index]<>0.0 then begin
    Silence:=false;
    break;
   end;
  end;
  if not Silence then begin
   break;
  end;
 end;
 Transient:=DetectTransient;
 GainIndex:=-1;
 Period:=0;
 if (not Silence) and (not Transient) and (FrameBytes>=(24*ChannelCount)) then begin
  GainIndex:=PitchAnalysis(Period);
 end;
 Tapset:=0;
 if GainIndex>=0 then begin
  Gain:=0.09375*(GainIndex+1);
 end else begin
  Gain:=0.0;
  Period:=0;
 end;
 Prefilter(Period,Gain,Tapset);

 // Digital silence over the whole window after the pre-filter: the silence flag alone, in two bytes
 if Silence then begin
  for Channel:=0 to ChannelCount-1 do begin
   for Index:=0 to (FrameSize+Overlap)-1 do begin
    if fInput[Channel][Index]<>0.0 then begin
     Silence:=false;
     break;
    end;
   end;
   if not Silence then begin
    break;
   end;
  end;
 end;
 if Silence then begin
  FrameBytes:=2;
 end;
 TotalBits:=FrameBytes*8;
 fRangeEncoder.Start(aOutput,FrameBytes);
 Tell:=fRangeEncoder.Tell;
 if Tell=1 then begin
  fRangeEncoder.EncodeBitLogP(Silence,15);
 end else begin
  Silence:=false;
 end;
 if Silence then begin
  for Channel:=0 to ChannelCount-1 do begin
   for Band:=0 to CountBands-1 do begin
    fOldBandEnergies[Channel][Band]:=-28.0;
   end;
  end;
  fPrefilterPeriod:=0;
  fPrefilterGain:=0.0;
  fPrefilterTapset:=0;
  fRangeEncoder.Done;
  fFinalRange:=fRangeEncoder.Range;
  result:=FrameBytes;
  exit;
 end;

 // The parameters of the post-filter: the octave of the period, the period within it, the gain, the tap set; then
 // the transient flag
 if (Tell+16)<=TotalBits then begin
  if GainIndex>=0 then begin
   fRangeEncoder.EncodeBitLogP(true,1);
   Octave:=PasLLMOpusILog(Period+1)-5;
   fRangeEncoder.EncodeUInt(Octave,6);
   fRangeEncoder.EncodeBits((Period+1)-(16 shl Octave),4+Octave);
   fRangeEncoder.EncodeBits(GainIndex,3);
   if (fRangeEncoder.Tell+2)<=TotalBits then begin
    fRangeEncoder.EncodeICDF(Tapset,PasLLMOpusCELTTapsetICDF,2);
   end;
  end else begin
   fRangeEncoder.EncodeBitLogP(false,1);
  end;
 end;
 fPrefilterPeriod:=Period;
 fPrefilterGain:=Gain;
 fPrefilterTapset:=Tapset;
 Tell:=fRangeEncoder.Tell;
 if (Tell+3)<=TotalBits then begin
  fRangeEncoder.EncodeBitLogP(Transient,3);
 end else begin
  Transient:=false;
 end;

 // The transform and the analysis of the bands
 Transform(Transient);
 ComputeEnergies;

 // The coarse energy, the time-frequency resolution, the spreading
 EncodeCoarseEnergy(TotalBits,FrameBytes);
 if (Transient or (GainIndex<0)) and (FrameBytes>=(20*ChannelCount)) then begin
  AnalyzeTF(Transient);
 end else begin
  for Band:=0 to CountBands-1 do begin
   fTFResolutions[Band]:=Ord(Transient);
  end;
 end;
 EncodeTF(Transient,TotalBits);
 Tell:=fRangeEncoder.Tell;
 if (Tell+4)<=TotalBits then begin
  if Transient then begin
   fSpread:=PasLLMOpusCELTSpreadNormal;
  end else begin
   fSpread:=SpreadingDecision;
  end;
  fRangeEncoder.EncodeICDF(fSpread,PasLLMOpusCELTSpreadICDF,5);
 end else begin
  fSpread:=PasLLMOpusCELTSpreadNormal;
 end;
 fLastSpread:=fSpread;

 // The caps and the boosts of the bands
 for Band:=0 to CountBands-1 do begin
  fCaps[Band]:=(((PasLLMOpusCELTCaps[CELTFrameLM,ChannelCount,Band]+64)*ChannelCount)*
                ((PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]) shl CELTFrameLM)) shr 2;
 end;
 DynamicAllocation(BitRate,FrameBytes);
 TotalBitsFrac:=TotalBits shl PasLLMOpusCELTBitResolution;
 Tell:=fRangeEncoder.TellFrac;
 TotalBoost:=0;
 DynallocLogP:=6;
 for Band:=0 to fEnd-1 do begin
  Width:=(ChannelCount*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band])) shl CELTFrameLM;
  Quanta:=Min(Width shl PasLLMOpusCELTBitResolution,Max(6 shl PasLLMOpusCELTBitResolution,Width));
  LoopLogP:=DynallocLogP;
  Boost:=0;
  Count:=0;
  while ((Tell+(LoopLogP shl PasLLMOpusCELTBitResolution))<(TotalBitsFrac-TotalBoost)) and (Boost<fCaps[Band]) do begin
   Flag:=Count<fOffsets[Band];
   fRangeEncoder.EncodeBitLogP(Flag,LoopLogP);
   Tell:=fRangeEncoder.TellFrac;
   if not Flag then begin
    break;
   end;
   inc(Boost,Quanta);
   inc(TotalBoost,Quanta);
   LoopLogP:=1;
   inc(Count);
  end;
  if Count>0 then begin
   DynallocLogP:=Max(2,DynallocLogP-1);
  end;
  fOffsets[Band]:=Boost;
 end;

 // The trim
 if (Tell+(6 shl PasLLMOpusCELTBitResolution))<=(TotalBitsFrac-TotalBoost) then begin
  Trim:=TrimAnalysis(BitRate);
  fRangeEncoder.EncodeICDF(Trim,PasLLMOpusCELTTrimICDF,7);
 end else begin
  Trim:=5;
 end;

 // The allocation
 Bits:=(((FrameBytes*8) shl PasLLMOpusCELTBitResolution)-fRangeEncoder.TellFrac)-1;
 if Transient and (Bits>=((CELTFrameLM+2) shl PasLLMOpusCELTBitResolution)) then begin
  AntiCollapseReserve:=1 shl PasLLMOpusCELTBitResolution;
 end else begin
  AntiCollapseReserve:=0;
 end;
 dec(Bits,AntiCollapseReserve);
 if ChannelCount=2 then begin
  Intensity:=IntensityOfRate(BitRate);
  DualStereo:=DualStereoAnalysis;
 end else begin
  Intensity:=0;
  DualStereo:=false;
 end;
 CodedBands:=ComputeAllocation(Trim,Intensity,DualStereo,Bits,Balance);
 if fLastCodedBands<>0 then begin
  fLastCodedBands:=Min(fLastCodedBands+1,Max(fLastCodedBands-1,CodedBands));
 end else begin
  fLastCodedBands:=CodedBands;
 end;

 // The fine energy, the shapes, the anti-collapse flag, the final energy
 EncodeFineEnergy;
 QuantizeAllBands(Transient,DualStereo,Intensity,((FrameBytes*8) shl PasLLMOpusCELTBitResolution)-AntiCollapseReserve,Balance,CodedBands);
 if AntiCollapseReserve>0 then begin
  fRangeEncoder.EncodeBits(1,1);
 end;
 EncodeFinalEnergy(TotalBits-fRangeEncoder.Tell);
 fRangeEncoder.Done;
 fFinalRange:=fRangeEncoder.Range;
 for Channel:=0 to ChannelCount-1 do begin
  for Band:=fEnd to CountBands-1 do begin
   fOldBandEnergies[Channel][Band]:=0.0;
  end;
 end;
 result:=FrameBytes;

end;

end.
