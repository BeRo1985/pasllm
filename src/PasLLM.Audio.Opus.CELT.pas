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
unit PasLLM.Audio.Opus.CELT;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// The CELT layer of Opus (RFC 6716, sections 4.3 and 5.3, with the updates of RFC 8251): what its encoder and its
// decoder share, and the decoder.
//
// Shared are the constants and tables of the one mode Opus uses (48 kHz, 21 bands, an overlap of 120 samples), the
// tables of the codebooks of the shapes, the integer helpers that both sides must compute alike, the complex FFT of
// the transforms and the bit allocation. The tables are those of the reference implementation (RFC 6716, appendix
// A): the edges of the bands in bins of a frame of 2.5 ms (table 55), the static allocation (table 57), the means of
// the band energies, the Laplace models of the coarse energy and the caps of the bands for each of the four frame
// sizes of 2.5 to 20 ms, mono and stereo, and the changes of the time-frequency resolution (tables 60 to 63).
//
// The tables of the codebooks are made at the start: V(N,K), the size of the codebook of K pulses in N dimensions
// (section 4.3.4.2), for N up to 176 and K up to 128 (saturated far above 2^32), log2 of the widths of the bands in
// eighths of a bit, and for each band at each depth of splitting the bits each count of pseudo-pulses takes, up to
// the largest count whose codebook still fits into 32 bits.
//
// The allocation (section 4.3.3) is the one routine of the bit stream that both sides run and that codes symbols on
// the way: the encoder writes the skip, intensity and dual stereo symbols it chose, the decoder reads them. It is
// given either a range encoder or a range decoder.
//
// The decoder handles one stream of one or two channels at 48 kHz: frames of 2.5, 5, 10 and 20 ms, alone (the CELT
// mode of Opus) or above band 17 behind the SILK layer in the same range coded frame (the hybrid mode). A frame is
// read in the order of the bit stream: the silence flag, the parameters of the post-filter, the transient flag, the
// coarse energies (section 4.3.2.1: the Laplace model, predicted from the frame before and the band below), the
// changes of the time-frequency resolution, the spreading, the boosts and the trim, then the allocation, the fine
// energies, the shapes of all bands, the anti-collapse flag and the final energy bits.
//
// The shapes (section 4.3.4) are vectors of unit norm per band: each band, or each half of a band split where its
// bits are more than one codebook can take, gets K pulses of the pyramid vector quantizer, whose index is decoded
// from V(N,K) codewords, normalized and rotated back by the spreading. A band without pulses is filled by folding the
// decoded bands below it (with a little noise), or with noise where there is nothing to fold. Stereo bands are mid
// and side with the angle between them, intensity stereo above a band, or left and right coded apart. Transient
// frames code eight (or 2^LM) short blocks interleaved, time and frequency resolution traded per band by Haar
// transforms, and blocks that came out empty are filled with noise at the level the energies of the frames before
// allow (anti-collapse).
//
// The synthesis multiplies the shapes by the band energies, transforms them by the inverse MDCT of the size of the
// frame (or of 2.5 ms per block in a transient frame) with the low-overlap window of 120 samples, adds the overlap of
// the frame before, filters the result by the comb filter of the pitch post-filter (cross-faded from the parameters
// of the frame before over the first 120 samples) and takes off the pre-emphasis. A mono frame given to a stereo
// decoder comes out on both channels, a stereo frame given to a mono decoder as their mean.
//
// A frame that is missing (no data, or one byte) is concealed: for the first frames of a loss the last period of the
// pitch is repeated and fades, after that and where no pitch was found the bands are filled with noise at a falling
// level. Concealment is not normative; the Opus decoder needs it only to bridge a change of mode without a redundant
// frame.
//
// Everything is computed in double precision. The arithmetic of the reference decoder is single precision floating
// point; the two agree to far below the noise of the codec.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Opus.RangeCoder;

const // The bands of the mode, the overlap of its window in samples, the size of its shortest transform (a block of
      // 2.5 ms) and log2 of the most blocks in a frame (eight, 20 ms)
      PasLLMOpusCELTCountBands=21;
      PasLLMOpusCELTOverlap=120;
      PasLLMOpusCELTShortBlockSize=120;
      PasLLMOpusCELTMaximumLM=3;

      // The resolution of the allocation (eighths of a bit), the offset of the fine energy bits, the most fine bits a
      // band takes, the offsets of the angle of a split
      PasLLMOpusCELTBitResolution=3;
      PasLLMOpusCELTFineOffset=21;
      PasLLMOpusCELTMaximumFineBits=8;
      PasLLMOpusCELTQThetaOffset=4;
      PasLLMOpusCELTQThetaOffsetTwoPhase=16;

      // The pseudo-pulses of the codebooks, the steps of the interpolation of the allocation and the rows of its
      // static table
      PasLLMOpusCELTMaximumPseudo=40;
      PasLLMOpusCELTLogMaximumPseudo=6;
      PasLLMOpusCELTAllocationSteps=6;
      PasLLMOpusCELTAllocationVectorCount=11;

      // The spreading (section 4.3.4.3)
      PasLLMOpusCELTSpreadNone=0;
      PasLLMOpusCELTSpreadLight=1;
      PasLLMOpusCELTSpreadNormal=2;
      PasLLMOpusCELTSpreadAggressive=3;

      // Full scale of the signal inside the codec, the coefficient of the pre- and de-emphasis, the smallest energy
      // of a vector
      PasLLMOpusCELTSignalScale=32768.0;
      PasLLMOpusCELTPreemphasisCoefficient=0.850006103515625;
      PasLLMOpusCELTEpsilon=1e-15;

      // The Laplace model of the coarse energy: the least probability of a value and the count of values that have
      // it at least
      PasLLMOpusCELTLaplaceMinimum=1;
      PasLLMOpusCELTLaplaceCount=16;

      // The largest band (176 bins of the last band of 20 ms) and the most pulses of a codebook
      PasLLMOpusCELTMaximumN=176;
      PasLLMOpusCELTMaximumK=128;

      // The periods of the pitch pre- and post-filter
      PasLLMOpusCELTCombMaximumPeriod=1024;
      PasLLMOpusCELTCombMinimumPeriod=15;

      // The samples kept per channel behind the frame being decoded: the history of the post-filter and of the
      // concealment
      PasLLMOpusCELTDecodeBufferSize=2048;

      // The largest frame (20 ms at 48 kHz)
      PasLLMOpusCELTMaximumFrameSize=960;

type TPasLLMOpusCELTValues=array of TPasLLMDouble;

     TPasLLMOpusCELTIntegers=array of TPasLLMInt32;

     TPasLLMOpusCELTBandValues=array[0..20] of TPasLLMDouble;

     TPasLLMOpusCELTChannelBandValues=array[0..1] of TPasLLMOpusCELTBandValues;

     TPasLLMOpusCELTBandIntegers=array[0..20] of TPasLLMInt32;

     TPasLLMOpusCELTChannelValues=array[0..1] of TPasLLMOpusCELTValues;

     TPasLLMOpusCELTChannelNumbers=array[0..1] of TPasLLMDouble;

     TPasLLMOpusCELTDoubleArray=array[0..65535] of TPasLLMDouble;
     PPasLLMOpusCELTDoubleArray=^TPasLLMOpusCELTDoubleArray;

     TPasLLMOpusCELTByteArray=array[0..65535] of TPasLLMUInt8;
     PPasLLMOpusCELTByteArray=^TPasLLMOpusCELTByteArray;

     TPasLLMOpusCELTComplex=record
      Real:TPasLLMDouble;
      Imaginary:TPasLLMDouble;
     end;
     PPasLLMOpusCELTComplex=^TPasLLMOpusCELTComplex;

     TPasLLMOpusCELTComplexArray=array[0..65535] of TPasLLMOpusCELTComplex;
     PPasLLMOpusCELTComplexArray=^TPasLLMOpusCELTComplexArray;

     TPasLLMOpusCELTComplexValues=array of TPasLLMOpusCELTComplex;

     TPasLLMOpusCELTFactors=array[0..63] of TPasLLMInt32;

     TPasLLMOpusCELTScratch=array[0..63] of TPasLLMOpusCELTComplex;

     TPasLLMOpusCELTBandEdges=array[0..21] of TPasLLMInt32;

     TPasLLMOpusCELTAllocationVectors=array[0..PasLLMOpusCELTAllocationVectorCount-1,0..20] of TPasLLMUInt8;

     TPasLLMOpusCELTEnergyMeans=array[0..20] of TPasLLMDouble;

     TPasLLMOpusCELTProbabilityModel=array[0..41] of TPasLLMUInt8;

     TPasLLMOpusCELTProbabilityModels=array[0..PasLLMOpusCELTMaximumLM,boolean] of TPasLLMOpusCELTProbabilityModel;

     TPasLLMOpusCELTCaps=array[0..PasLLMOpusCELTMaximumLM,1..2,0..20] of TPasLLMUInt8;

     TPasLLMOpusCELTTFSelectTable=array[0..PasLLMOpusCELTMaximumLM,0..7] of TPasLLMInt32;

     TPasLLMOpusCELTLMValues=array[0..PasLLMOpusCELTMaximumLM] of TPasLLMDouble;

     TPasLLMOpusCELTLog2FracTable=array[0..23] of TPasLLMInt32;

     TPasLLMOpusCELTTrimICDF=array[0..10] of TPasLLMUInt8;

     TPasLLMOpusCELTSpreadICDF=array[0..3] of TPasLLMUInt8;

     TPasLLMOpusCELTSmallEnergyICDF=array[0..2] of TPasLLMUInt8;

     TPasLLMOpusCELTOrderyTable=array[0..29] of TPasLLMInt32;

     TPasLLMOpusCELTExp2Table=array[0..7] of TPasLLMInt32;

     TPasLLMOpusCELTSpreadFactors=array[1..3] of TPasLLMInt32;

     TPasLLMOpusCELTCombTaps=array[0..2,0..2] of TPasLLMDouble;

     TPasLLMOpusCELTTapsetICDF=array[0..2] of TPasLLMUInt8;

     TPasLLMOpusCELTCodewordCounts=array[0..PasLLMOpusCELTMaximumN,0..PasLLMOpusCELTMaximumK] of TPasLLMUInt64;

     TPasLLMOpusCELTCacheIndices=array[0..4,0..20] of TPasLLMInt32;

     TPasLLMOpusCELTCacheBits=array of TPasLLMUInt8;

     TPasLLMOpusCELTLogN=array[0..20] of TPasLLMInt32;

     // The bit allocation of a frame (section 4.3.3), what goes in and what comes out
     TPasLLMOpusCELTAllocation=record
      // Given: the first band coded and the band after the last, the channels coded, log2 of the blocks of 2.5 ms of
      // the frame, the trim, the total in eighths of a bit, the boosts and the caps of the bands in eighths, and for
      // the choice of the encoder which bands to skip, the bands coded in the frame before and the last band that
      // carries signal
      StartBand:TPasLLMInt32;
      EndBand:TPasLLMInt32;
      Channels:TPasLLMInt32;
      LM:TPasLLMInt32;
      Trim:TPasLLMInt32;
      Total:TPasLLMInt32;
      Offsets:TPasLLMOpusCELTBandIntegers;
      Caps:TPasLLMOpusCELTBandIntegers;
      PreviousCodedBands:TPasLLMInt32;
      SignalBandwidth:TPasLLMInt32;
      // Chosen by the encoder (the first band of intensity stereo is held at most at the bands coded), read by the
      // decoder
      Intensity:TPasLLMInt32;
      DualStereo:boolean;
      // Found: the bands coded, the bits over the caps carried on to the shapes, the bits of the shape of each band
      // in eighths, its fine energy bits and their priority in the final pass
      CodedBands:TPasLLMInt32;
      Balance:TPasLLMInt32;
      Pulses:TPasLLMOpusCELTBandIntegers;
      FineQuant:TPasLLMOpusCELTBandIntegers;
      FinePriority:TPasLLMOpusCELTBandIntegers;
     end;
     PPasLLMOpusCELTAllocation=^TPasLLMOpusCELTAllocation;

     { TPasLLMOpusCELTFFT }

     // A complex FFT of any size whose factors are 2, 3, 4 and 5, decimated in time, unscaled
     TPasLLMOpusCELTFFT=class
      private
       fSize:TPasLLMInt32;
       fFactors:TPasLLMOpusCELTFactors;
       fCountFactors:TPasLLMInt32;
       fTwiddles:TPasLLMOpusCELTComplexValues;
       fScratch:TPasLLMOpusCELTScratch;
       procedure Work(const aOutput,aInput:PPasLLMOpusCELTComplexArray;const aStride,aFactor:TPasLLMInt32);
      public
       constructor Create(const aSize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Execute(const aInput,aOutput:PPasLLMOpusCELTComplexArray);
      public
       property Size:TPasLLMInt32 read fSize;
     end;

     TPasLLMOpusCELTEnergies=array[0..(2*PasLLMOpusCELTCountBands)-1] of TPasLLMDouble;

     TPasLLMOpusCELTCollapseMasks=array[0..(2*PasLLMOpusCELTCountBands)-1] of TPasLLMUInt32;

     TPasLLMOpusCELTDecoderIntegers=array of TPasLLMInt32;

     { TPasLLMOpusCELTInverseMDCT }

     // The inverse MDCT of N/2 bins into N samples, through a complex FFT of N/4; the first and last of the overlap are
     // mirrored against the folded tail of the block before, which the caller keeps in place in the output (time
     // domain aliasing cancellation)
     TPasLLMOpusCELTInverseMDCT=class
      private
       fSize:TPasLLMInt32;
       fFFT:TPasLLMOpusCELTFFT;
       fTrig:TPasLLMOpusCELTValues;
       fWorkIn:TPasLLMOpusCELTComplexValues;
       fWorkOut:TPasLLMOpusCELTComplexValues;
      public
       constructor Create(const aSize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // The N/2 bins at aInput every aStride into aOutput: the folded block at aOverlap/2 on, the first aOverlap
       // samples mixed with what is there by the window aWindow of aOverlap values
       procedure Backward(const aInput:PPasLLMOpusCELTDoubleArray;const aStride:TPasLLMInt32;
                          const aOutput,aWindow:PPasLLMOpusCELTDoubleArray;const aOverlap:TPasLLMInt32);
      public
       property Size:TPasLLMInt32 read fSize;
     end;

     TPasLLMOpusCELTInverseMDCTs=array[0..PasLLMOpusCELTMaximumLM] of TPasLLMOpusCELTInverseMDCT;

     { TPasLLMOpusCELTDecoder }

     TPasLLMOpusCELTDecoder=class
      private
       // The channels put out (1 or 2), the channels coded in the stream, the first coded band (17 in the hybrid
       // mode) and the band after the last, whether the phase of intensity stereo may be inverted
       fChannels:TPasLLMInt32;
       fStreamChannels:TPasLLMInt32;
       fStartBand:TPasLLMInt32;
       fEndBand:TPasLLMInt32;
       fDisableInversion:boolean;
       // The state of the range decoder after the last frame (also the seed of the noise of the folding)
       fRange:TPasLLMUInt32;
       // The concealment: the frames lost in a row, the period of the pitch found on the first of them, whether the
       // history is good for a repetition of the pitch
       fLossCount:TPasLLMInt32;
       fConcealmentPitch:TPasLLMInt32;
       fSkipPitchConcealment:boolean;
       // The post-filter of the frame before and of the one before that, the memory of the de-emphasis
       fPostfilterPeriod:TPasLLMInt32;
       fPostfilterPeriodOld:TPasLLMInt32;
       fPostfilterGain:TPasLLMDouble;
       fPostfilterGainOld:TPasLLMDouble;
       fPostfilterTapset:TPasLLMInt32;
       fPostfilterTapsetOld:TPasLLMInt32;
       fPreemphasisMemory:TPasLLMOpusCELTChannelNumbers;
       // Per channel the decoded signal before the de-emphasis: the history, the frame and the folded tail of its
       // last transform
       fDecodeMemory:TPasLLMOpusCELTChannelValues;
       // The band energies of the last frame, the two before for the anti-collapse, the background level for the
       // concealment, two channels of 21 bands each
       fOldBandEnergies:TPasLLMOpusCELTEnergies;
       fOldLogEnergies:TPasLLMOpusCELTEnergies;
       fOldLogEnergies2:TPasLLMOpusCELTEnergies;
       fBackgroundLogEnergies:TPasLLMOpusCELTEnergies;
       fWindow:TPasLLMOpusCELTValues;
       fInverseMDCTs:TPasLLMOpusCELTInverseMDCTs;
       fOwnRangeDecoder:TPasLLMOpusRangeDecoder;
       // The room of the work: the shapes of both channels, the bins of one, the shapes kept for folding, the pulses
       // of a codeword, a buffer for the reordering of blocks
       fShapes:TPasLLMOpusCELTValues;
       fFrequencies:TPasLLMOpusCELTValues;
       fFrequencies2:TPasLLMOpusCELTValues;
       fNorm:TPasLLMOpusCELTValues;
       fPulseVector:TPasLLMOpusCELTDecoderIntegers;
       fReordered:TPasLLMOpusCELTValues;
       fConcealment:TPasLLMOpusCELTValues;
       // The context of the decoding of the shapes of a frame
       fDecoder:TPasLLMOpusRangeDecoder;
       fBand:TPasLLMInt32;
       fIntensity:TPasLLMInt32;
       fSpread:TPasLLMInt32;
       fTFChange:TPasLLMInt32;
       fRemainingBits:TPasLLMInt32;
       fSeed:TPasLLMUInt32;
       function DecodePulses(const aN,aK:TPasLLMInt32):TPasLLMDouble;
       function AlgebraicUnquantize(const aX:PPasLLMOpusCELTDoubleArray;const aN,aK,aBlocks:TPasLLMInt32;
                                    const aGain:TPasLLMDouble):TPasLLMUInt32;
       function QuantizeBandN1(const aX,aY,aLowbandOut:PPasLLMOpusCELTDoubleArray):TPasLLMUInt32;
       procedure ComputeTheta(const aN:TPasLLMInt32;var aBits:TPasLLMInt32;const aBlocks,aBlocks0,aLM:TPasLLMInt32;const aStereo:boolean;
                              var aFill:TPasLLMUInt32;out aInvert:boolean;out aMid,aSide,aDelta,aTheta,aQAlloc:TPasLLMInt32);
       function QuantizePartition(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32;
                                  const aLowband:PPasLLMOpusCELTDoubleArray;const aLM:TPasLLMInt32;const aGain:TPasLLMDouble;
                                  const aFill:TPasLLMUInt32):TPasLLMUInt32;
       function QuantizeBand(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32;const aLowband:PPasLLMOpusCELTDoubleArray;
                             const aLM:TPasLLMInt32;const aLowbandOut:PPasLLMOpusCELTDoubleArray;const aGain:TPasLLMDouble;
                             const aLowbandScratch:PPasLLMOpusCELTDoubleArray;const aFill:TPasLLMUInt32):TPasLLMUInt32;
       function QuantizeBandStereo(const aX,aY:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32;
                                   const aLowband:PPasLLMOpusCELTDoubleArray;const aLM:TPasLLMInt32;
                                   const aLowbandOut,aLowbandScratch:PPasLLMOpusCELTDoubleArray;const aFill:TPasLLMUInt32):TPasLLMUInt32;
       procedure QuantizeAllBands(const aStreamChannels:TPasLLMInt32;const aCollapseMasks:PPasLLMUInt32;
                                  const aAllocation:TPasLLMOpusCELTAllocation;const aShortBlocks:boolean;
                                  const aTFResolutions:TPasLLMOpusCELTBandIntegers;const aTotalBits,aLM:TPasLLMInt32);
       procedure AntiCollapse(const aStreamChannels,aSize,aLM:TPasLLMInt32;const aCollapseMasks:PPasLLMUInt32;
                              const aPulses:TPasLLMOpusCELTBandIntegers;const aSeed:TPasLLMUInt32);
       procedure DenormaliseBands(const aX,aFrequencies:PPasLLMOpusCELTDoubleArray;const aEnergies:PPasLLMDouble;
                                  const aEndBand,aBlocks:TPasLLMInt32;const aSilence:boolean);
       procedure Synthesis(const aStreamChannels,aFrameSize,aEndBand,aLM:TPasLLMInt32;const aTransient,aSilence:boolean);
       procedure CombFilter(const aBuffer:PPasLLMOpusCELTDoubleArray;const aOldPeriod,aNewPeriod,aCount:TPasLLMInt32;
                            const aOldGain,aNewGain:TPasLLMDouble;const aOldTapset,aNewTapset:TPasLLMInt32);
       procedure Deemphasis(const aFrameSize:TPasLLMInt32;const aOutput:PPasLLMDouble;const aAccumulate:boolean);
       procedure DecodeLost(const aFrameSize,aLM:TPasLLMInt32);
       function FindPitch:TPasLLMInt32;
       procedure DecodeFrame(const aDecoder:TPasLLMOpusRangeDecoder;const aLength,aFrameSize,aLM:TPasLLMInt32);
      public
       // A decoder that puts out aChannels (1 or 2)
       constructor Create(const aChannels:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // Back to the state of a new decoder
       procedure Reset;
       // One frame of aFrameSize samples (120, 240, 480 or 960) from aLength bytes at aData into aOutput, interleaved
       // by the channels put out, added to what is there where aAccumulate; aRangeDecoder, where given, has read the
       // frame up to where CELT begins (the hybrid mode), otherwise the frame is read from its start. No data or one
       // byte conceals the frame. False for a frame size not allowed
       function Decode(const aData:TPasLLMPointer;const aLength,aFrameSize:TPasLLMInt32;const aOutput:PPasLLMDouble;
                       const aAccumulate:boolean;const aRangeDecoder:TPasLLMOpusRangeDecoder):boolean;
      public
       property Channels:TPasLLMInt32 read fChannels;
       property StreamChannels:TPasLLMInt32 read fStreamChannels write fStreamChannels;
       property StartBand:TPasLLMInt32 read fStartBand write fStartBand;
       property EndBand:TPasLLMInt32 read fEndBand write fEndBand;
       property DisableInversion:boolean read fDisableInversion write fDisableInversion;
       property FinalRange:TPasLLMUInt32 read fRange;
     end;

// The edges of the bands in bins of a frame of 2.5 ms (table 55); a frame of 2^LM blocks has 2^LM times as many
const PasLLMOpusCELTBandEdges:TPasLLMOpusCELTBandEdges=(0,1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,34,40,48,60,78,100);

      // The static allocation of table 57 in 1/32 bit per bin, one row per quality
      PasLLMOpusCELTAllocationVectors:TPasLLMOpusCELTAllocationVectors=
       (
        (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),
        (90,80,75,69,63,56,49,40,34,29,20,18,10,0,0,0,0,0,0,0,0),
        (110,100,90,84,78,71,65,58,51,45,39,32,26,20,12,0,0,0,0,0,0),
        (118,110,103,93,86,80,75,70,65,59,53,47,40,31,23,15,4,0,0,0,0),
        (126,119,112,104,95,89,83,78,72,66,60,54,47,39,32,25,17,12,1,0,0),
        (134,127,120,114,103,97,91,85,78,72,66,60,54,47,41,35,29,23,16,10,1),
        (144,137,130,124,113,107,101,95,88,82,76,70,64,57,51,45,39,33,26,15,1),
        (152,145,138,132,123,117,111,105,98,92,86,80,74,67,61,55,49,43,36,20,1),
        (162,155,148,142,133,127,121,115,108,102,96,90,84,77,71,65,59,53,46,30,1),
        (172,165,158,152,143,137,131,125,118,112,106,100,94,87,81,75,69,63,56,45,20),
        (200,200,200,200,200,200,200,200,198,193,188,183,178,173,168,163,158,153,148,129,104)
       );

      // The mean of the log energy of each band, taken off before the coarse quantization
      PasLLMOpusCELTEnergyMeans:TPasLLMOpusCELTEnergyMeans=
       (
        6.4375,6.25,5.75,5.3125,5.0625,4.8125,4.5,4.375,4.875,4.6875,4.5625,4.4375,4.875,4.625,4.3125,4.5,4.375,
        4.625,4.75,4.4375,3.75
       );

      // The prediction of the coarse energy of each frame size: from the frame before (alpha) and from the band below
      // (beta) in inter frames, and from the band below in intra frames
      PasLLMOpusCELTPredictionCoefficients:TPasLLMOpusCELTLMValues=
       (
        29440.0/32768.0,26112.0/32768.0,21248.0/32768.0,16384.0/32768.0
       );

      PasLLMOpusCELTBetaCoefficients:TPasLLMOpusCELTLMValues=
       (
        30147.0/32768.0,22282.0/32768.0,12124.0/32768.0,6554.0/32768.0
       );

      PasLLMOpusCELTBetaIntra=4915.0/32768.0;

      // The Laplace models of the coarse energy for frames of 2.5, 5, 10 and 20 ms, inter and intra: per band the
      // probability of a zero (in 1/256) and the decay (in 1/512)
      PasLLMOpusCELTProbabilityModels:TPasLLMOpusCELTProbabilityModels=
       (
        (
         (
          72,127,65,129,66,128,65,128,64,128,62,128,64,128,64,128,92,78,92,79,92,78,90,79,116,41,115,40,
          114,40,132,26,132,26,145,17,161,12,176,10,177,11
         ),
         (
          24,179,48,138,54,135,54,132,53,134,56,133,55,132,55,132,61,114,70,96,74,88,75,88,87,74,89,66,
          91,67,100,59,108,50,120,40,122,37,97,43,78,50
         )
        ),
        (
         (
          83,78,84,81,88,75,86,74,87,71,90,73,93,74,93,74,109,40,114,36,117,34,117,34,143,17,145,18,
          146,19,162,12,165,10,178,7,189,6,190,8,177,9
         ),
         (
          23,178,54,115,63,102,66,98,69,99,74,89,71,91,73,91,78,89,86,80,92,66,93,64,102,59,103,60,
          104,60,117,52,123,44,138,35,133,31,97,38,77,45
         )
        ),
        (
         (
          61,90,93,60,105,42,107,41,110,45,116,38,113,38,112,38,124,26,132,27,136,19,140,20,155,14,159,16,
          158,18,170,13,177,10,187,8,192,6,175,9,159,10
         ),
         (
          21,178,59,110,71,86,75,85,84,83,91,66,88,73,87,72,92,75,98,72,105,58,107,54,115,52,114,55,
          112,56,129,51,132,40,150,33,140,29,98,35,77,42
         )
        ),
        (
         (
          42,121,96,66,108,43,111,40,117,44,123,32,120,36,119,33,127,33,134,34,139,21,147,23,152,20,158,25,
          154,26,166,21,173,16,184,13,184,10,150,13,139,15
         ),
         (
          22,178,63,114,74,82,84,83,92,82,103,62,96,72,96,67,101,73,107,72,113,55,118,52,125,52,118,52,
          117,55,135,49,137,39,157,32,145,29,97,33,77,40
         )
        )
       );

      // The caps of the bands per frame size, mono and stereo, in 1/32 bit per bin less 64
      PasLLMOpusCELTCaps:TPasLLMOpusCELTCaps=
       (
        (
         (224,224,224,224,224,224,224,224,160,160,160,160,185,185,185,178,178,168,134,61,37),
         (224,224,224,224,224,224,224,224,240,240,240,240,207,207,207,198,198,183,144,66,40)
        ),
        (
         (160,160,160,160,160,160,160,160,185,185,185,185,193,193,193,183,183,172,138,64,38),
         (240,240,240,240,240,240,240,240,207,207,207,207,204,204,204,193,193,180,143,66,40)
        ),
        (
         (185,185,185,185,185,185,185,185,193,193,193,193,193,193,193,183,183,172,138,65,39),
         (207,207,207,207,207,207,207,207,204,204,204,204,201,201,201,188,188,176,141,66,40)
        ),
        (
         (193,193,193,193,193,193,193,193,193,193,193,193,194,194,194,184,184,173,139,65,39),
         (204,204,204,204,204,204,204,204,201,201,201,201,198,198,198,187,187,175,140,66,40)
        )
       );

      // The changes of the time-frequency resolution per frame size (tables 60 to 63) by the transient flag, the
      // tf_select flag and the flag of the band
      PasLLMOpusCELTTFSelectTable:TPasLLMOpusCELTTFSelectTable=
       (
        (0,-1,0,-1,0,-1,0,-1),
        (0,-1,0,-2,1,0,1,-1),
        (0,-2,0,-3,2,0,1,-1),
        (0,-2,0,-3,3,0,1,-1)
       );

      // The cost of a uniform symbol of n+1 values in eighths of a bit, rounded up
      PasLLMOpusCELTLog2FracTable:TPasLLMOpusCELTLog2FracTable=(0,8,13,16,19,21,23,24,26,27,28,29,30,31,32,32,33,34,34,35,36,36,37,37);

      PasLLMOpusCELTTrimICDF:TPasLLMOpusCELTTrimICDF=(126,124,119,109,87,41,19,9,4,2,0);

      PasLLMOpusCELTSpreadICDF:TPasLLMOpusCELTSpreadICDF=(25,23,2,0);

      PasLLMOpusCELTSmallEnergyICDF:TPasLLMOpusCELTSmallEnergyICDF=(2,1,0);

      // The order of sequency of the Hadamard transforms of 2, 4, 8 and 16 blocks, one after the other
      PasLLMOpusCELTOrderyTable:TPasLLMOpusCELTOrderyTable=(1,0,3,0,2,1,7,0,4,3,6,1,5,2,15,0,8,7,12,3,11,4,14,1,9,6,13,2,10,5);

      // 2^(n/8) in Q14
      PasLLMOpusCELTExp2Table:TPasLLMOpusCELTExp2Table=(16384,17866,19483,21247,23170,25267,27554,30048);

      PasLLMOpusCELTSpreadFactors:TPasLLMOpusCELTSpreadFactors=(15,10,5);

      // The taps of the comb filter of the post-filter (section 4.3.7.1): at the period, one off it and two off it,
      // per tap set
      PasLLMOpusCELTCombTaps:TPasLLMOpusCELTCombTaps=
       (
        (0.3066406250,0.2170410156,0.1296386719),
        (0.4638671875,0.2680664062,0.0),
        (0.7998046875,0.1000976562,0.0)
       );

      PasLLMOpusCELTTapsetICDF:TPasLLMOpusCELTTapsetICDF=(2,1,0);

// The tables of the codebooks, filled once at initialization and unchanged afterwards
var PasLLMOpusCELTCodewordCounts:TPasLLMOpusCELTCodewordCounts;
    PasLLMOpusCELTCacheIndices:TPasLLMOpusCELTCacheIndices;
    PasLLMOpusCELTCacheBits:TPasLLMOpusCELTCacheBits;
    PasLLMOpusCELTLogN:TPasLLMOpusCELTLogN;

// The base-2 logarithm of aValue in 2^-aFraction units, rounded up as the decoder does it
function PasLLMOpusCELTLog2Frac(const aValue:TPasLLMUInt32;const aFraction:TPasLLMInt32):TPasLLMInt32;

// The count of pulses of a pseudo-pulse index
function PasLLMOpusCELTGetPulses(const aIndex:TPasLLMInt32):TPasLLMInt32;

// The count of pseudo-pulses whose bits come nearest to aBits, for a band at the depth aLM
function PasLLMOpusCELTBitsToPulses(const aBand,aLM,aBits:TPasLLMInt32):TPasLLMInt32;

// The bits of aPulses pseudo-pulses in eighths
function PasLLMOpusCELTPulsesToBits(const aBand,aLM,aPulses:TPasLLMInt32):TPasLLMInt32;

// The product of two values of 16 bits in Q15, rounded, as the decoder computes it
function PasLLMOpusCELTFracMul16(const aA,aB:TPasLLMInt32):TPasLLMInt32;

// The cosine of the angle aX in units of pi/32768 in Q15, as the decoder computes it
function PasLLMOpusCELTBitExactCos(const aX:TPasLLMInt32):TPasLLMInt32;

// log2 of aSine/aCosine in Q11, as the decoder computes it
function PasLLMOpusCELTBitExactLog2Tan(const aSine,aCosine:TPasLLMInt32):TPasLLMInt32;

// The count of the steps of the angle of a split of aN by the bits aBits
function PasLLMOpusCELTComputeQN(const aN,aBits,aOffset,aPulseCap:TPasLLMInt32;const aStereo:boolean):TPasLLMInt32;

// One level of the Haar transform between neighbors aStride apart
procedure PasLLMOpusCELTHaar1(const aX:PPasLLMOpusCELTDoubleArray;const aN0,aStride:TPasLLMInt32);

// The bins of aStride interleaved blocks put one block after the other, in the order of sequency where aHadamard;
// aWork holds aN0*aStride values
procedure PasLLMOpusCELTDeinterleave(const aX,aWork:PPasLLMOpusCELTDoubleArray;const aN0,aStride:TPasLLMInt32;const aHadamard:boolean);

// The inverse: the blocks one after the other interleaved again
procedure PasLLMOpusCELTInterleave(const aX,aWork:PPasLLMOpusCELTDoubleArray;const aN0,aStride:TPasLLMInt32;const aHadamard:boolean);

// The spreading of a band of aLength in aBlocks blocks with aK pulses (section 4.3.4.3): aDirection 1 is the
// rotation of the encoder before the search, -1 the one of the decoder after the decoding of the pulses
procedure PasLLMOpusCELTExpRotation(const aX:PPasLLMOpusCELTDoubleArray;const aLength,aDirection,aBlocks,aK,aSpread:TPasLLMInt32);

// The probability of a magnitude of one of the Laplace model, each sign
function PasLLMOpusCELTLaplaceFrequency1(const aZero,aDecay:TPasLLMInt32):TPasLLMInt32;

// The bit allocation of section 4.3.3 into aAllocation: through aEncoder the encoder writes its choices of skipping,
// intensity and dual stereo, through aDecoder (aEncoder nil) the decoder reads them
procedure PasLLMOpusCELTComputeAllocation(var aAllocation:TPasLLMOpusCELTAllocation;const aEncoder:TPasLLMOpusRangeEncoder;
                                          const aDecoder:TPasLLMOpusRangeDecoder);

implementation

const CELTDecoderMemorySize=PasLLMOpusCELTDecodeBufferSize+PasLLMOpusCELTOverlap;

      CELTConcealmentPitchMinimum=100;
      CELTConcealmentPitchMaximum=720;

type TPasLLMOpusCELTIntegerArray=array[0..65535] of TPasLLMInt32;
     PPasLLMOpusCELTIntegerArray=^TPasLLMOpusCELTIntegerArray;

     TPasLLMOpusCELTMaskArray=array[0..65535] of TPasLLMUInt32;
     PPasLLMOpusCELTMaskArray=^TPasLLMOpusCELTMaskArray;

     TPasLLMOpusCELTBitTable=array[0..15] of TPasLLMUInt32;

// The masks of the blocks with energy before and after a recombination of the time-frequency resolution
const CELTBitInterleaveTable:TPasLLMOpusCELTBitTable=(0,1,1,1,2,3,3,3,2,3,3,3,2,3,3,3);

      CELTBitDeinterleaveTable:TPasLLMOpusCELTBitTable=($00,$03,$0c,$0f,$30,$33,$3c,$3f,$c0,$c3,$cc,$cf,$f0,$f3,$fc,$ff);

// The sum of two sizes of codebooks, held at 2^62 so that it cannot overflow
function CELTSaturatedAdd(const aA,aB:TPasLLMUInt64):TPasLLMUInt64;
const Limit=TPasLLMUInt64(1) shl 62;
begin
 if (aA>=Limit) or (aB>=Limit) or ((aA+aB)>=Limit) then begin
  result:=Limit;
 end else begin
  result:=aA+aB;
 end;
end;

function PasLLMOpusCELTLog2Frac(const aValue:TPasLLMUInt32;const aFraction:TPasLLMInt32):TPasLLMInt32;
var Value:TPasLLMUInt32;
    Fraction,Bits,Step:TPasLLMInt32;
begin
 Value:=aValue;
 Bits:=PasLLMOpusILog(Value);
 if (Value and (Value-1))<>0 then begin
  if Bits>16 then begin
   Value:=((Value-1) shr (Bits-16))+1;
  end else begin
   Value:=Value shl (16-Bits);
  end;
  Bits:=(Bits-1) shl aFraction;
  Fraction:=aFraction;
  repeat
   Step:=Value shr 16;
   inc(Bits,Step shl Fraction);
   Value:=(Value+TPasLLMUInt32(Step)) shr Step;
   Value:=TPasLLMUInt32(((TPasLLMUInt64(Value)*Value)+$7fff) shr 15);
   dec(Fraction);
  until Fraction<0;
  if Value>$8000 then begin
   inc(Bits);
  end;
  result:=Bits;
 end else begin
  result:=(Bits-1) shl aFraction;
 end;
end;

function PasLLMOpusCELTGetPulses(const aIndex:TPasLLMInt32):TPasLLMInt32;
begin
 if aIndex<8 then begin
  result:=aIndex;
 end else begin
  result:=(8+(aIndex and 7)) shl ((aIndex shr 3)-1);
 end;
end;

// The tables the coding of the shapes needs: the size V(N,K) of each codebook (section 4.3.4.2), log2 of the widths
// of the bands in eighths, and for each band at each depth of splitting the bits each count of pseudo-pulses takes,
// up to the largest count whose codebook still fits into 32 bits
procedure InitializeCELTTables;
var Dimension,PulseCount,Level,Band,Width,Count,Pulse:TPasLLMInt32;
begin

 // V(N,K)=V(N-1,K)+V(N,K-1)+V(N-1,K-1), saturated
 for Dimension:=0 to PasLLMOpusCELTMaximumN do begin
  for PulseCount:=0 to PasLLMOpusCELTMaximumK do begin
   if PulseCount=0 then begin
    PasLLMOpusCELTCodewordCounts[Dimension,PulseCount]:=1;
   end else if Dimension=0 then begin
    PasLLMOpusCELTCodewordCounts[Dimension,PulseCount]:=0;
   end else begin
    PasLLMOpusCELTCodewordCounts[Dimension,PulseCount]:=CELTSaturatedAdd(CELTSaturatedAdd(PasLLMOpusCELTCodewordCounts[Dimension-1,PulseCount],
                                                                                         PasLLMOpusCELTCodewordCounts[Dimension,PulseCount-1]),
                                                                        PasLLMOpusCELTCodewordCounts[Dimension-1,PulseCount-1]);
   end;
  end;
 end;

 // log2 of the widths of the bands
 for Band:=0 to 20 do begin
  Width:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
  PasLLMOpusCELTLogN[Band]:=PasLLMOpusCELTLog2Frac(Width,PasLLMOpusCELTBitResolution);
 end;

 // The bits of each count of pseudo-pulses, per depth and band, one list after the other
 PasLLMOpusCELTCacheBits:=nil;
 Count:=0;
 for Level:=0 to 4 do begin
  for Band:=0 to 20 do begin
   Width:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
   Dimension:=(Width shl Level) shr 1;
   if Dimension=0 then begin
    PasLLMOpusCELTCacheIndices[Level,Band]:=-1;
    continue;
   end;
   PulseCount:=0;
   while (PulseCount<PasLLMOpusCELTMaximumPseudo) and
         (PasLLMOpusCELTCodewordCounts[Dimension,PasLLMOpusCELTGetPulses(PulseCount+1)]<(TPasLLMUInt64(1) shl 32)) do begin
    inc(PulseCount);
   end;
   if length(PasLLMOpusCELTCacheBits)<=(Count+PulseCount) then begin
    SetLength(PasLLMOpusCELTCacheBits,((Count+PulseCount)*2)+16);
   end;
   PasLLMOpusCELTCacheIndices[Level,Band]:=Count;
   PasLLMOpusCELTCacheBits[Count]:=TPasLLMUInt8(PulseCount);
   for Pulse:=1 to PulseCount do begin
    if Dimension=1 then begin
     PasLLMOpusCELTCacheBits[Count+Pulse]:=TPasLLMUInt8((1 shl PasLLMOpusCELTBitResolution)-1);
    end else begin
     PasLLMOpusCELTCacheBits[Count+Pulse]:=
      TPasLLMUInt8(PasLLMOpusCELTLog2Frac(TPasLLMUInt32(PasLLMOpusCELTCodewordCounts[Dimension,PasLLMOpusCELTGetPulses(Pulse)]),
                                          PasLLMOpusCELTBitResolution)-1);
    end;
   end;
   inc(Count,PulseCount+1);
  end;
 end;
 SetLength(PasLLMOpusCELTCacheBits,Count);

end;

function PasLLMOpusCELTBitsToPulses(const aBand,aLM,aBits:TPasLLMInt32):TPasLLMInt32;
var Cache:PPasLLMOpusCELTByteArray;
    Low,High,Middle,Index,Bits,LowBits:TPasLLMInt32;
begin
 Cache:=@PasLLMOpusCELTCacheBits[PasLLMOpusCELTCacheIndices[aLM+1,aBand]];
 Low:=0;
 High:=Cache^[0];
 Bits:=aBits-1;
 for Index:=0 to PasLLMOpusCELTLogMaximumPseudo-1 do begin
  Middle:=((Low+High)+1) shr 1;
  if Cache^[Middle]>=Bits then begin
   High:=Middle;
  end else begin
   Low:=Middle;
  end;
 end;
 if Low=0 then begin
  LowBits:=-1;
 end else begin
  LowBits:=Cache^[Low];
 end;
 if (Bits-LowBits)<=(Cache^[High]-Bits) then begin
  result:=Low;
 end else begin
  result:=High;
 end;
end;

function PasLLMOpusCELTPulsesToBits(const aBand,aLM,aPulses:TPasLLMInt32):TPasLLMInt32;
begin
 if aPulses=0 then begin
  result:=0;
 end else begin
  result:=PPasLLMOpusCELTByteArray(@PasLLMOpusCELTCacheBits[PasLLMOpusCELTCacheIndices[aLM+1,aBand]])^[aPulses]+1;
 end;
end;

function PasLLMOpusCELTFracMul16(const aA,aB:TPasLLMInt32):TPasLLMInt32;
begin
 result:=PasLLMAudioShiftRight32(16384+(TPasLLMInt32(TPasLLMInt16(aA))*TPasLLMInt32(TPasLLMInt16(aB))),15);
end;

function PasLLMOpusCELTBitExactCos(const aX:TPasLLMInt32):TPasLLMInt32;
var Square:TPasLLMInt32;
begin
 Square:=TPasLLMInt16((4096+(aX*aX)) shr 13);
 Square:=TPasLLMInt16((32767-Square)+
                      PasLLMOpusCELTFracMul16(Square,(-7651)+PasLLMOpusCELTFracMul16(Square,8277+PasLLMOpusCELTFracMul16(-626,Square))));
 result:=1+Square;
end;

function PasLLMOpusCELTBitExactLog2Tan(const aSine,aCosine:TPasLLMInt32):TPasLLMInt32;
var LogCosine,LogSine,Sine,Cosine:TPasLLMInt32;
begin
 LogCosine:=PasLLMOpusILog(TPasLLMUInt32(aCosine));
 LogSine:=PasLLMOpusILog(TPasLLMUInt32(aSine));
 Cosine:=aCosine shl (15-LogCosine);
 Sine:=aSine shl (15-LogSine);
 result:=(((LogSine-LogCosine)*(1 shl 11))+
          PasLLMOpusCELTFracMul16(Sine,PasLLMOpusCELTFracMul16(Sine,-2597)+7932))-
         PasLLMOpusCELTFracMul16(Cosine,PasLLMOpusCELTFracMul16(Cosine,-2597)+7932);
end;

function PasLLMOpusCELTComputeQN(const aN,aBits,aOffset,aPulseCap:TPasLLMInt32;const aStereo:boolean):TPasLLMInt32;
var N2,QB:TPasLLMInt32;
begin
 N2:=(2*aN)-1;
 if aStereo and (aN=2) then begin
  dec(N2);
 end;
 QB:=(aBits+(N2*aOffset)) div N2;
 QB:=Min((aBits-aPulseCap)-(4 shl PasLLMOpusCELTBitResolution),QB);
 QB:=Min(8 shl PasLLMOpusCELTBitResolution,QB);
 if QB<((1 shl PasLLMOpusCELTBitResolution) shr 1) then begin
  result:=1;
 end else begin
  result:=PasLLMOpusCELTExp2Table[QB and 7] shr (14-(QB shr PasLLMOpusCELTBitResolution));
  result:=((result+1) shr 1) shl 1;
 end;
end;

procedure PasLLMOpusCELTHaar1(const aX:PPasLLMOpusCELTDoubleArray;const aN0,aStride:TPasLLMInt32);
var Index,Pair,Half:TPasLLMInt32;
    First,Second:TPasLLMDouble;
begin
 Half:=aN0 shr 1;
 for Index:=0 to aStride-1 do begin
  for Pair:=0 to Half-1 do begin
   First:=0.70710678118654752*aX^[((aStride*2)*Pair)+Index];
   Second:=0.70710678118654752*aX^[(aStride*((2*Pair)+1))+Index];
   aX^[((aStride*2)*Pair)+Index]:=First+Second;
   aX^[(aStride*((2*Pair)+1))+Index]:=First-Second;
  end;
 end;
end;

procedure PasLLMOpusCELTDeinterleave(const aX,aWork:PPasLLMOpusCELTDoubleArray;const aN0,aStride:TPasLLMInt32;const aHadamard:boolean);
var Index,Bin,Order:TPasLLMInt32;
begin
 for Index:=0 to aStride-1 do begin
  if aHadamard then begin
   Order:=PasLLMOpusCELTOrderyTable[(aStride-2)+Index];
  end else begin
   Order:=Index;
  end;
  for Bin:=0 to aN0-1 do begin
   aWork^[(Order*aN0)+Bin]:=aX^[(Bin*aStride)+Index];
  end;
 end;
 Move(aWork^[0],aX^[0],(aN0*aStride)*SizeOf(TPasLLMDouble));
end;

procedure PasLLMOpusCELTInterleave(const aX,aWork:PPasLLMOpusCELTDoubleArray;const aN0,aStride:TPasLLMInt32;const aHadamard:boolean);
var Index,Bin,Order:TPasLLMInt32;
begin
 for Index:=0 to aStride-1 do begin
  if aHadamard then begin
   Order:=PasLLMOpusCELTOrderyTable[(aStride-2)+Index];
  end else begin
   Order:=Index;
  end;
  for Bin:=0 to aN0-1 do begin
   aWork^[(Bin*aStride)+Index]:=aX^[(Order*aN0)+Bin];
  end;
 end;
 Move(aWork^[0],aX^[0],(aN0*aStride)*SizeOf(TPasLLMDouble));
end;

// The rotations of one pass of the spreading forth and back
procedure CELTExpRotation1(const aX:PPasLLMOpusCELTDoubleArray;const aLength,aStride:TPasLLMInt32;const aCosine,aSine:TPasLLMDouble);
var Index:TPasLLMInt32;
    First,Second:TPasLLMDouble;
begin
 for Index:=0 to (aLength-aStride)-1 do begin
  First:=aX^[Index];
  Second:=aX^[Index+aStride];
  aX^[Index+aStride]:=(aCosine*Second)+(aSine*First);
  aX^[Index]:=(aCosine*First)-(aSine*Second);
 end;
 for Index:=(aLength-(2*aStride))-1 downto 0 do begin
  First:=aX^[Index];
  Second:=aX^[Index+aStride];
  aX^[Index+aStride]:=(aCosine*Second)+(aSine*First);
  aX^[Index]:=(aCosine*First)-(aSine*Second);
 end;
end;

procedure PasLLMOpusCELTExpRotation(const aX:PPasLLMOpusCELTDoubleArray;const aLength,aDirection,aBlocks,aK,aSpread:TPasLLMInt32);
var Gain,Theta,Cosine,Sine:TPasLLMDouble;
    Stride2,BlockLength,Block:TPasLLMInt32;
begin
 if ((2*aK)>=aLength) or (aSpread=PasLLMOpusCELTSpreadNone) then begin
  exit;
 end;
 Gain:=aLength/(aLength+(PasLLMOpusCELTSpreadFactors[aSpread]*aK));
 Theta:=(0.5*Gain)*Gain;
 Cosine:=cos((0.5*pi)*Theta);
 Sine:=sin((0.5*pi)*Theta);
 Stride2:=0;
 if aLength>=(8*aBlocks) then begin
  Stride2:=1;
  while ((((Stride2*Stride2)+Stride2)*aBlocks)+(aBlocks shr 2))<aLength do begin
   inc(Stride2);
  end;
 end;
 BlockLength:=aLength div aBlocks;
 for Block:=0 to aBlocks-1 do begin
  if aDirection<0 then begin
   if Stride2>0 then begin
    CELTExpRotation1(@aX^[Block*BlockLength],BlockLength,Stride2,Sine,Cosine);
   end;
   CELTExpRotation1(@aX^[Block*BlockLength],BlockLength,1,Cosine,Sine);
  end else begin
   CELTExpRotation1(@aX^[Block*BlockLength],BlockLength,1,Cosine,-Sine);
   if Stride2>0 then begin
    CELTExpRotation1(@aX^[Block*BlockLength],BlockLength,Stride2,Sine,-Cosine);
   end;
  end;
 end;
end;

function PasLLMOpusCELTLaplaceFrequency1(const aZero,aDecay:TPasLLMInt32):TPasLLMInt32;
begin
 result:=(((32768-(PasLLMOpusCELTLaplaceMinimum*(2*PasLLMOpusCELTLaplaceCount)))-aZero)*(16384-aDecay)) shr 15;
end;

procedure PasLLMOpusCELTComputeAllocation(var aAllocation:TPasLLMOpusCELTAllocation;const aEncoder:TPasLLMOpusRangeEncoder;
                                          const aDecoder:TPasLLMOpusRangeDecoder);
var Channels,LM,Start,EndBand,Total,Low,High,Middle,Band,Step,Width,Bins,N0,PSum,Bits,Bits1Band,Bits2Band,SkipStart,SkipReserve,
    IntensityReserve,DualStereoReserve,AllocationFloor,Stereo,LogM,CodedBands,Left,PerCoefficient,Remainder,BandWidth,BandBits,
    DepthThreshold,Balance,Excess,Denominator,NClogN,Offset,ExtraFine,ExtraBits,Fine,Value:TPasLLMInt32;
    Done,Keep:boolean;
    Bits1,Bits2,Thresholds,TrimOffsets:TPasLLMOpusCELTBandIntegers;
begin
 Channels:=aAllocation.Channels;
 LM:=aAllocation.LM;
 Start:=aAllocation.StartBand;
 EndBand:=aAllocation.EndBand;
 Total:=Max(aAllocation.Total,0);
 SkipStart:=Start;
 for Band:=0 to PasLLMOpusCELTCountBands-1 do begin
  Bits1[Band]:=0;
  Bits2[Band]:=0;
  Thresholds[Band]:=0;
  TrimOffsets[Band]:=0;
  aAllocation.Pulses[Band]:=0;
  aAllocation.FineQuant[Band]:=0;
  aAllocation.FinePriority[Band]:=0;
 end;

 // The reservations of the symbols coded on the way
 if Total>=(1 shl PasLLMOpusCELTBitResolution) then begin
  SkipReserve:=1 shl PasLLMOpusCELTBitResolution;
 end else begin
  SkipReserve:=0;
 end;
 dec(Total,SkipReserve);
 IntensityReserve:=0;
 DualStereoReserve:=0;
 if Channels=2 then begin
  IntensityReserve:=PasLLMOpusCELTLog2FracTable[EndBand-Start];
  if IntensityReserve>Total then begin
   IntensityReserve:=0;
  end else begin
   dec(Total,IntensityReserve);
   if Total>=(1 shl PasLLMOpusCELTBitResolution) then begin
    DualStereoReserve:=1 shl PasLLMOpusCELTBitResolution;
   end;
   dec(Total,DualStereoReserve);
  end;
 end;

 // The thresholds below which a band gets no shape, and the tilt of the trim
 for Band:=Start to EndBand-1 do begin
  Width:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
  Thresholds[Band]:=Max(Channels shl PasLLMOpusCELTBitResolution,(((3*Width) shl LM) shl PasLLMOpusCELTBitResolution) shr 4);
  TrimOffsets[Band]:=PasLLMAudioShiftRight32((((Channels*Width)*((aAllocation.Trim-5)-LM))*((EndBand-Band)-1))*
                                             (1 shl (LM+PasLLMOpusCELTBitResolution)),6);
  if (Width shl LM)=1 then begin
   dec(TrimOffsets[Band],Channels shl PasLLMOpusCELTBitResolution);
  end;
 end;

 // The highest row of the static table that fits
 Low:=1;
 High:=PasLLMOpusCELTAllocationVectorCount-1;
 repeat
  Done:=false;
  PSum:=0;
  Middle:=(Low+High) shr 1;
  for Band:=EndBand-1 downto Start do begin
   Bins:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
   Bits:=(((Channels*Bins)*PasLLMOpusCELTAllocationVectors[Middle,Band]) shl LM) shr 2;
   if Bits>0 then begin
    Bits:=Max(0,Bits+TrimOffsets[Band]);
   end;
   inc(Bits,aAllocation.Offsets[Band]);
   if (Bits>=Thresholds[Band]) or Done then begin
    Done:=true;
    inc(PSum,Min(Bits,aAllocation.Caps[Band]));
   end else if Bits>=(Channels shl PasLLMOpusCELTBitResolution) then begin
    inc(PSum,Channels shl PasLLMOpusCELTBitResolution);
   end;
  end;
  if PSum>Total then begin
   High:=Middle-1;
  end else begin
   Low:=Middle+1;
  end;
 until Low>High;
 High:=Low;
 dec(Low);

 // The rows below and above, between which the allocation is interpolated
 for Band:=Start to EndBand-1 do begin
  Bins:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
  Bits1Band:=(((Channels*Bins)*PasLLMOpusCELTAllocationVectors[Low,Band]) shl LM) shr 2;
  if High>=PasLLMOpusCELTAllocationVectorCount then begin
   Bits2Band:=aAllocation.Caps[Band];
  end else begin
   Bits2Band:=(((Channels*Bins)*PasLLMOpusCELTAllocationVectors[High,Band]) shl LM) shr 2;
  end;
  if Bits1Band>0 then begin
   Bits1Band:=Max(0,Bits1Band+TrimOffsets[Band]);
  end;
  if Bits2Band>0 then begin
   Bits2Band:=Max(0,Bits2Band+TrimOffsets[Band]);
  end;
  if Low>0 then begin
   inc(Bits1Band,aAllocation.Offsets[Band]);
  end;
  inc(Bits2Band,aAllocation.Offsets[Band]);
  if aAllocation.Offsets[Band]>0 then begin
   SkipStart:=Band;
  end;
  Bits2Band:=Max(0,Bits2Band-Bits1Band);
  Bits1[Band]:=Bits1Band;
  Bits2[Band]:=Bits2Band;
 end;

 // The interpolation in steps of 1/64
 AllocationFloor:=Channels shl PasLLMOpusCELTBitResolution;
 Stereo:=Ord(Channels>1);
 LogM:=LM shl PasLLMOpusCELTBitResolution;
 Low:=0;
 High:=1 shl PasLLMOpusCELTAllocationSteps;
 for Step:=0 to PasLLMOpusCELTAllocationSteps-1 do begin
  Middle:=(Low+High) shr 1;
  PSum:=0;
  Done:=false;
  for Band:=EndBand-1 downto Start do begin
   Value:=Bits1[Band]+((Middle*Bits2[Band]) shr PasLLMOpusCELTAllocationSteps);
   if (Value>=Thresholds[Band]) or Done then begin
    Done:=true;
    inc(PSum,Min(Value,aAllocation.Caps[Band]));
   end else if Value>=AllocationFloor then begin
    inc(PSum,AllocationFloor);
   end;
  end;
  if PSum>Total then begin
   High:=Middle;
  end else begin
   Low:=Middle;
  end;
 end;
 PSum:=0;
 Done:=false;
 for Band:=EndBand-1 downto Start do begin
  Value:=Bits1[Band]+((Low*Bits2[Band]) shr PasLLMOpusCELTAllocationSteps);
  if (Value<Thresholds[Band]) and (not Done) then begin
   if Value>=AllocationFloor then begin
    Value:=AllocationFloor;
   end else begin
    Value:=0;
   end;
  end else begin
   Done:=true;
  end;
  Value:=Min(Value,aAllocation.Caps[Band]);
  aAllocation.Pulses[Band]:=Value;
  inc(PSum,Value);
 end;

 // The bands skipped from the top down. The flag that ends the skipping is the encoder's choice: a band is kept with
 // half a bit a bin, a little less if it was coded in the frame before; the decoder reads it
 CodedBands:=EndBand;
 while true do begin
  Band:=CodedBands-1;
  if Band<=SkipStart then begin
   inc(Total,SkipReserve);
   break;
  end;
  Left:=Total-PSum;
  PerCoefficient:=Left div (PasLLMOpusCELTBandEdges[CodedBands]-PasLLMOpusCELTBandEdges[Start]);
  dec(Left,(PasLLMOpusCELTBandEdges[CodedBands]-PasLLMOpusCELTBandEdges[Start])*PerCoefficient);
  Remainder:=Max(Left-(PasLLMOpusCELTBandEdges[Band]-PasLLMOpusCELTBandEdges[Start]),0);
  BandWidth:=PasLLMOpusCELTBandEdges[CodedBands]-PasLLMOpusCELTBandEdges[Band];
  BandBits:=(aAllocation.Pulses[Band]+(PerCoefficient*BandWidth))+Remainder;
  if BandBits>=Max(Thresholds[Band],AllocationFloor+(1 shl PasLLMOpusCELTBitResolution)) then begin
   if assigned(aEncoder) then begin
    if CodedBands>17 then begin
     if Band<aAllocation.PreviousCodedBands then begin
      DepthThreshold:=7;
     end else begin
      DepthThreshold:=9;
     end;
    end else begin
     DepthThreshold:=0;
    end;
    Keep:=(CodedBands<=(Start+2)) or
          ((BandBits>((((DepthThreshold*BandWidth) shl LM) shl PasLLMOpusCELTBitResolution) shr 4)) and
           (Band<=aAllocation.SignalBandwidth));
    aEncoder.EncodeBitLogP(Keep,1);
   end else begin
    Keep:=aDecoder.DecodeBitLogP(1);
   end;
   if Keep then begin
    break;
   end;
   inc(PSum,1 shl PasLLMOpusCELTBitResolution);
   dec(BandBits,1 shl PasLLMOpusCELTBitResolution);
  end;
  dec(PSum,aAllocation.Pulses[Band]+IntensityReserve);
  if IntensityReserve>0 then begin
   IntensityReserve:=PasLLMOpusCELTLog2FracTable[Band-Start];
  end;
  inc(PSum,IntensityReserve);
  if BandBits>=AllocationFloor then begin
   inc(PSum,AllocationFloor);
   aAllocation.Pulses[Band]:=AllocationFloor;
  end else begin
   aAllocation.Pulses[Band]:=0;
  end;
  dec(CodedBands);
 end;

 // The intensity and dual stereo parameters
 if IntensityReserve>0 then begin
  if assigned(aEncoder) then begin
   aAllocation.Intensity:=Min(aAllocation.Intensity,CodedBands);
   aEncoder.EncodeUInt(TPasLLMUInt32(aAllocation.Intensity-Start),TPasLLMUInt32((CodedBands+1)-Start));
  end else begin
   aAllocation.Intensity:=Start+TPasLLMInt32(aDecoder.DecodeUInt(TPasLLMUInt32((CodedBands+1)-Start)));
  end;
 end else begin
  aAllocation.Intensity:=0;
 end;
 if aAllocation.Intensity<=Start then begin
  inc(Total,DualStereoReserve);
  DualStereoReserve:=0;
 end;
 if DualStereoReserve>0 then begin
  if assigned(aEncoder) then begin
   aEncoder.EncodeBitLogP(aAllocation.DualStereo,1);
  end else begin
   aAllocation.DualStereo:=aDecoder.DecodeBitLogP(1);
  end;
 end else begin
  aAllocation.DualStereo:=false;
 end;

 // What is left spread over the coded bands by their widths
 Left:=Total-PSum;
 PerCoefficient:=Left div (PasLLMOpusCELTBandEdges[CodedBands]-PasLLMOpusCELTBandEdges[Start]);
 dec(Left,(PasLLMOpusCELTBandEdges[CodedBands]-PasLLMOpusCELTBandEdges[Start])*PerCoefficient);
 for Band:=Start to CodedBands-1 do begin
  inc(aAllocation.Pulses[Band],PerCoefficient*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]));
 end;
 for Band:=Start to CodedBands-1 do begin
  Value:=Min(Left,PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]);
  inc(aAllocation.Pulses[Band],Value);
  dec(Left,Value);
 end;

 // Each band split into fine energy and shape, what goes over the cap carried to the next band
 Balance:=0;
 Band:=Start;
 while Band<CodedBands do begin
  N0:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
  Bins:=N0 shl LM;
  Bits:=aAllocation.Pulses[Band]+Balance;
  if Bins>1 then begin
   Excess:=Max(Bits-aAllocation.Caps[Band],0);
   aAllocation.Pulses[Band]:=Bits-Excess;
   Denominator:=Channels*Bins;
   if (Channels=2) and (Bins>2) and (not aAllocation.DualStereo) and (Band<aAllocation.Intensity) then begin
    inc(Denominator);
   end;
   NClogN:=Denominator*(PasLLMOpusCELTLogN[Band]+LogM);
   Offset:=(NClogN shr 1)-(Denominator*PasLLMOpusCELTFineOffset);
   if Bins=2 then begin
    inc(Offset,(Denominator shl PasLLMOpusCELTBitResolution) shr 2);
   end;
   if (aAllocation.Pulses[Band]+Offset)<((Denominator*2) shl PasLLMOpusCELTBitResolution) then begin
    inc(Offset,NClogN shr 2);
   end else if (aAllocation.Pulses[Band]+Offset)<((Denominator*3) shl PasLLMOpusCELTBitResolution) then begin
    inc(Offset,NClogN shr 3);
   end;
   Fine:=Max(0,(aAllocation.Pulses[Band]+Offset)+(Denominator shl (PasLLMOpusCELTBitResolution-1)));
   Fine:=(Fine div Denominator) shr PasLLMOpusCELTBitResolution;
   if (Channels*Fine)>(aAllocation.Pulses[Band] shr PasLLMOpusCELTBitResolution) then begin
    Fine:=(aAllocation.Pulses[Band] shr Stereo) shr PasLLMOpusCELTBitResolution;
   end;
   Fine:=Min(Fine,PasLLMOpusCELTMaximumFineBits);
   aAllocation.FinePriority[Band]:=Ord((Fine*(Denominator shl PasLLMOpusCELTBitResolution))>=(aAllocation.Pulses[Band]+Offset));
   dec(aAllocation.Pulses[Band],(Channels*Fine) shl PasLLMOpusCELTBitResolution);
   aAllocation.FineQuant[Band]:=Fine;
  end else begin
   Excess:=Max(0,Bits-(Channels shl PasLLMOpusCELTBitResolution));
   aAllocation.Pulses[Band]:=Bits-Excess;
   aAllocation.FineQuant[Band]:=0;
   aAllocation.FinePriority[Band]:=1;
  end;
  if Excess>0 then begin
   ExtraFine:=Min(Excess shr (Stereo+PasLLMOpusCELTBitResolution),PasLLMOpusCELTMaximumFineBits-aAllocation.FineQuant[Band]);
   inc(aAllocation.FineQuant[Band],ExtraFine);
   ExtraBits:=(ExtraFine*Channels) shl PasLLMOpusCELTBitResolution;
   aAllocation.FinePriority[Band]:=Ord(ExtraBits>=(Excess-Balance));
   dec(Excess,ExtraBits);
  end;
  Balance:=Excess;
  inc(Band);
 end;
 aAllocation.Balance:=Balance;

 // The skipped bands put all their bits into fine energy
 for Band:=CodedBands to EndBand-1 do begin
  aAllocation.FineQuant[Band]:=(aAllocation.Pulses[Band] shr Stereo) shr PasLLMOpusCELTBitResolution;
  aAllocation.Pulses[Band]:=0;
  aAllocation.FinePriority[Band]:=Ord(aAllocation.FineQuant[Band]<1);
 end;
 aAllocation.CodedBands:=CodedBands;

end;

{ TPasLLMOpusCELTFFT }

constructor TPasLLMOpusCELTFFT.Create(const aSize:TPasLLMInt32);
var Remaining,Radix,Index:TPasLLMInt32;
    Angle:TPasLLMDouble;
begin
 inherited Create;
 fSize:=aSize;

 // The factors, fours first
 Remaining:=fSize;
 fCountFactors:=0;
 while Remaining>1 do begin
  if (Remaining and 3)=0 then begin
   Radix:=4;
  end else if (Remaining and 1)=0 then begin
   Radix:=2;
  end else if (Remaining mod 3)=0 then begin
   Radix:=3;
  end else if (Remaining mod 5)=0 then begin
   Radix:=5;
  end else begin
   Radix:=Remaining;
  end;
  Remaining:=Remaining div Radix;
  fFactors[fCountFactors*2]:=Radix;
  fFactors[(fCountFactors*2)+1]:=Remaining;
  inc(fCountFactors);
 end;

 // The turns e^(-2*pi*i*k/size)
 fTwiddles:=nil;
 SetLength(fTwiddles,fSize);
 for Index:=0 to fSize-1 do begin
  Angle:=((-2.0*pi)*Index)/fSize;
  fTwiddles[Index].Real:=cos(Angle);
  fTwiddles[Index].Imaginary:=sin(Angle);
 end;

end;

destructor TPasLLMOpusCELTFFT.Destroy;
begin
 fTwiddles:=nil;
 inherited Destroy;
end;

// The transform of the values aStride apart at aInput into aOutput, by the factors from aFactor on: the smaller
// transforms of every Radix-th value, then the butterflies of Radix over them
procedure TPasLLMOpusCELTFFT.Work(const aOutput,aInput:PPasLLMOpusCELTComplexArray;const aStride,aFactor:TPasLLMInt32);
var Radix,Count,Index,Part,Target,TurnStep,Root:TPasLLMInt32;
    Turn:TPasLLMOpusCELTComplex;
    SumReal,SumImaginary,ValueReal,ValueImaginary:TPasLLMDouble;
begin
 Radix:=fFactors[aFactor*2];
 Count:=fFactors[(aFactor*2)+1];
 if Count=1 then begin
  for Part:=0 to Radix-1 do begin
   aOutput^[Part]:=aInput^[Part*aStride];
  end;
 end else begin
  for Part:=0 to Radix-1 do begin
   Work(@aOutput^[Part*Count],@aInput^[Part*aStride],aStride*Radix,aFactor+1);
  end;
 end;
 TurnStep:=aStride*Count;
 for Index:=0 to Count-1 do begin
  for Part:=0 to Radix-1 do begin
   Turn:=fTwiddles[(Part*Index)*aStride];
   ValueReal:=aOutput^[Index+(Part*Count)].Real;
   ValueImaginary:=aOutput^[Index+(Part*Count)].Imaginary;
   fScratch[Part].Real:=(ValueReal*Turn.Real)-(ValueImaginary*Turn.Imaginary);
   fScratch[Part].Imaginary:=(ValueReal*Turn.Imaginary)+(ValueImaginary*Turn.Real);
  end;
  for Target:=0 to Radix-1 do begin
   SumReal:=fScratch[0].Real;
   SumImaginary:=fScratch[0].Imaginary;
   Root:=0;
   for Part:=1 to Radix-1 do begin
    inc(Root,Target);
    if Root>=Radix then begin
     dec(Root,Radix);
    end;
    Turn:=fTwiddles[Root*TurnStep];
    SumReal:=SumReal+((fScratch[Part].Real*Turn.Real)-(fScratch[Part].Imaginary*Turn.Imaginary));
    SumImaginary:=SumImaginary+((fScratch[Part].Real*Turn.Imaginary)+(fScratch[Part].Imaginary*Turn.Real));
   end;
   aOutput^[Index+(Target*Count)].Real:=SumReal;
   aOutput^[Index+(Target*Count)].Imaginary:=SumImaginary;
  end;
 end;
end;

procedure TPasLLMOpusCELTFFT.Execute(const aInput,aOutput:PPasLLMOpusCELTComplexArray);
begin
 if fSize=1 then begin
  aOutput^[0]:=aInput^[0];
 end else begin
  Work(aOutput,aInput,1,0);
 end;
end;

// The linear congruential generator of the noise
function CELTRandom(const aSeed:TPasLLMUInt32):TPasLLMUInt32;
begin
 result:=TPasLLMUInt32((TPasLLMUInt64(aSeed)*1664525)+1013904223);
end;

// The integer square root, rounded down
function CELTIntegerSquareRoot(const aValue:TPasLLMUInt32):TPasLLMUInt32;
begin
 result:=trunc(sqrt(aValue*1.0));
 while (TPasLLMUInt64(result)*result)>aValue do begin
  dec(result);
 end;
 while (TPasLLMUInt64(result+1)*(result+1))<=aValue do begin
  inc(result);
 end;
end;

// The vector scaled to aGain over its norm
procedure CELTRenormaliseVector(const aX:PPasLLMOpusCELTDoubleArray;const aN:TPasLLMInt32;const aGain:TPasLLMDouble);
var Index:TPasLLMInt32;
    Energy,Gain:TPasLLMDouble;
begin
 Energy:=PasLLMOpusCELTEpsilon;
 for Index:=0 to aN-1 do begin
  Energy:=Energy+sqr(aX^[Index]);
 end;
 Gain:=aGain/sqrt(Energy);
 for Index:=0 to aN-1 do begin
  aX^[Index]:=aX^[Index]*Gain;
 end;
end;

// Which of aBlocks blocks of the codeword at aPulses have a pulse
function CELTExtractCollapseMask(const aPulses:PPasLLMOpusCELTIntegerArray;const aN,aBlocks:TPasLLMInt32):TPasLLMUInt32;
var Block,Index,N0:TPasLLMInt32;
    Any:boolean;
begin
 if aBlocks<=1 then begin
  result:=1;
  exit;
 end;
 N0:=aN div aBlocks;
 result:=0;
 for Block:=0 to aBlocks-1 do begin
  Any:=false;
  for Index:=0 to N0-1 do begin
   if aPulses^[(Block*N0)+Index]<>0 then begin
    Any:=true;
    break;
   end;
  end;
  if Any then begin
   result:=result or (TPasLLMUInt32(1) shl Block);
  end;
 end;
end;

// Mid and side of a stereo band back into left and right, each of unit norm
procedure CELTStereoMerge(const aX,aY:PPasLLMOpusCELTDoubleArray;const aMid:TPasLLMDouble;const aN:TPasLLMInt32);
var Index:TPasLLMInt32;
    Cross,Side,Left,Right,LeftGain,RightGain,MidValue,SideValue:TPasLLMDouble;
begin
 Cross:=0.0;
 Side:=0.0;
 for Index:=0 to aN-1 do begin
  Cross:=Cross+(aY^[Index]*aX^[Index]);
  Side:=Side+(aY^[Index]*aY^[Index]);
 end;
 Cross:=Cross*aMid;
 Left:=((aMid*aMid)+Side)-(2.0*Cross);
 Right:=((aMid*aMid)+Side)+(2.0*Cross);
 if (Right<6e-4) or (Left<6e-4) then begin
  Move(aX^[0],aY^[0],aN*SizeOf(TPasLLMDouble));
  exit;
 end;
 LeftGain:=1.0/sqrt(Left);
 RightGain:=1.0/sqrt(Right);
 for Index:=0 to aN-1 do begin
  MidValue:=aMid*aX^[Index];
  SideValue:=aY^[Index];
  aX^[Index]:=LeftGain*(MidValue-SideValue);
  aY^[Index]:=RightGain*(MidValue+SideValue);
 end;
end;

{ TPasLLMOpusCELTInverseMDCT }

constructor TPasLLMOpusCELTInverseMDCT.Create(const aSize:TPasLLMInt32);
var Index:TPasLLMInt32;
begin
 inherited Create;
 fSize:=aSize;
 fFFT:=TPasLLMOpusCELTFFT.Create(fSize shr 2);
 fTrig:=nil;
 SetLength(fTrig,fSize shr 1);
 for Index:=0 to (fSize shr 1)-1 do begin
  fTrig[Index]:=cos(((2.0*pi)*(Index+0.125))/fSize);
 end;
 fWorkIn:=nil;
 fWorkOut:=nil;
 SetLength(fWorkIn,fSize shr 2);
 SetLength(fWorkOut,fSize shr 2);
end;

destructor TPasLLMOpusCELTInverseMDCT.Destroy;
begin
 FreeAndNil(fFFT);
 fTrig:=nil;
 fWorkIn:=nil;
 fWorkOut:=nil;
 inherited Destroy;
end;

procedure TPasLLMOpusCELTInverseMDCT.Backward(const aInput:PPasLLMOpusCELTDoubleArray;const aStride:TPasLLMInt32;
                                              const aOutput,aWindow:PPasLLMOpusCELTDoubleArray;const aOverlap:TPasLLMInt32);
var Index,Half,Quarter:TPasLLMInt32;
    First,Second,Real,Imaginary,Cosine,Sine:TPasLLMDouble;
    Folded:PPasLLMOpusCELTDoubleArray;
begin
 Half:=fSize shr 1;
 Quarter:=fSize shr 2;

 // The turn before the FFT, real and imaginary swapped for a forward transform
 for Index:=0 to Quarter-1 do begin
  First:=aInput^[(2*Index)*aStride];
  Second:=aInput^[aStride*((Half-1)-(2*Index))];
  fWorkIn[Index].Imaginary:=(Second*fTrig[Index])+(First*fTrig[Quarter+Index]);
  fWorkIn[Index].Real:=(First*fTrig[Index])-(Second*fTrig[Quarter+Index]);
 end;
 fFFT.Execute(@fWorkIn[0],@fWorkOut[0]);

 // The turn after it, from both ends of the folded block
 Folded:=@aOutput^[aOverlap shr 1];
 for Index:=0 to ((Quarter+1) shr 1)-1 do begin
  Real:=fWorkOut[Index].Imaginary;
  Imaginary:=fWorkOut[Index].Real;
  Cosine:=fTrig[Index];
  Sine:=fTrig[Quarter+Index];
  Folded^[2*Index]:=(Real*Cosine)+(Imaginary*Sine);
  Folded^[(Half-1)-(2*Index)]:=(Real*Sine)-(Imaginary*Cosine);
  Real:=fWorkOut[(Quarter-1)-Index].Imaginary;
  Imaginary:=fWorkOut[(Quarter-1)-Index].Real;
  Cosine:=fTrig[(Quarter-Index)-1];
  Sine:=fTrig[(Half-Index)-1];
  Folded^[(Half-2)-(2*Index)]:=(Real*Cosine)+(Imaginary*Sine);
  Folded^[(2*Index)+1]:=(Real*Sine)-(Imaginary*Cosine);
 end;

 // The overlap mirrored against the tail of the block before
 for Index:=0 to (aOverlap shr 1)-1 do begin
  First:=aOutput^[(aOverlap-1)-Index];
  Second:=aOutput^[Index];
  aOutput^[Index]:=(Second*aWindow^[(aOverlap-1)-Index])-(First*aWindow^[Index]);
  aOutput^[(aOverlap-1)-Index]:=(Second*aWindow^[Index])+(First*aWindow^[(aOverlap-1)-Index]);
 end;

end;

{ TPasLLMOpusCELTDecoder }

constructor TPasLLMOpusCELTDecoder.Create(const aChannels:TPasLLMInt32);
var Channel,Index,Level:TPasLLMInt32;
begin
 inherited Create;
 fChannels:=Min(Max(aChannels,1),2);
 fStreamChannels:=fChannels;
 fStartBand:=0;
 fEndBand:=PasLLMOpusCELTCountBands;
 fDisableInversion:=false;
 for Channel:=0 to 1 do begin
  fDecodeMemory[Channel]:=nil;
  SetLength(fDecodeMemory[Channel],CELTDecoderMemorySize);
 end;

 // The low-overlap window: sin(pi/2*sin(pi/2*(n+1/2)/L)^2)
 fWindow:=nil;
 SetLength(fWindow,PasLLMOpusCELTOverlap);
 for Index:=0 to PasLLMOpusCELTOverlap-1 do begin
  fWindow[Index]:=sin((0.5*pi)*sqr(sin(((0.5*pi)*(Index+0.5))/PasLLMOpusCELTOverlap)));
 end;

 // The inverse transforms of 20, 10, 5 and 2.5 ms
 for Level:=0 to PasLLMOpusCELTMaximumLM do begin
  fInverseMDCTs[Level]:=TPasLLMOpusCELTInverseMDCT.Create((2*PasLLMOpusCELTMaximumFrameSize) shr Level);
 end;
 fOwnRangeDecoder:=TPasLLMOpusRangeDecoder.Create;
 fDecoder:=nil;

 // The room of the work
 fShapes:=nil;
 fFrequencies:=nil;
 fFrequencies2:=nil;
 fNorm:=nil;
 fPulseVector:=nil;
 fReordered:=nil;
 fConcealment:=nil;
 SetLength(fShapes,2*PasLLMOpusCELTMaximumFrameSize);
 SetLength(fFrequencies,PasLLMOpusCELTMaximumFrameSize);
 SetLength(fFrequencies2,PasLLMOpusCELTMaximumFrameSize);
 SetLength(fNorm,2*PasLLMOpusCELTMaximumFrameSize);
 SetLength(fPulseVector,PasLLMOpusCELTMaximumN+4);
 SetLength(fReordered,PasLLMOpusCELTMaximumFrameSize);
 SetLength(fConcealment,PasLLMOpusCELTDecodeBufferSize+PasLLMOpusCELTOverlap);
 Reset;
end;

destructor TPasLLMOpusCELTDecoder.Destroy;
var Channel,Level:TPasLLMInt32;
begin
 for Level:=0 to PasLLMOpusCELTMaximumLM do begin
  FreeAndNil(fInverseMDCTs[Level]);
 end;
 FreeAndNil(fOwnRangeDecoder);
 for Channel:=0 to 1 do begin
  fDecodeMemory[Channel]:=nil;
 end;
 fWindow:=nil;
 fShapes:=nil;
 fFrequencies:=nil;
 fFrequencies2:=nil;
 fNorm:=nil;
 fPulseVector:=nil;
 fReordered:=nil;
 fConcealment:=nil;
 inherited Destroy;
end;

procedure TPasLLMOpusCELTDecoder.Reset;
var Channel,Index:TPasLLMInt32;
begin
 fRange:=0;
 fLossCount:=0;
 fConcealmentPitch:=CELTConcealmentPitchMinimum;
 fSkipPitchConcealment:=true;
 fPostfilterPeriod:=0;
 fPostfilterPeriodOld:=0;
 fPostfilterGain:=0.0;
 fPostfilterGainOld:=0.0;
 fPostfilterTapset:=0;
 fPostfilterTapsetOld:=0;
 for Channel:=0 to 1 do begin
  fPreemphasisMemory[Channel]:=0.0;
  FillChar(fDecodeMemory[Channel][0],CELTDecoderMemorySize*SizeOf(TPasLLMDouble),0);
 end;
 for Index:=0 to (2*PasLLMOpusCELTCountBands)-1 do begin
  fOldBandEnergies[Index]:=0.0;
  fOldLogEnergies[Index]:=-28.0;
  fOldLogEnergies2[Index]:=-28.0;
  fBackgroundLogEnergies[Index]:=0.0;
 end;
end;

// The codeword of aK pulses in aN dimensions (section 4.3.4.2) into fPulseVector, the sum of the squares of its
// pulses returned
function TPasLLMOpusCELTDecoder.DecodePulses(const aN,aK:TPasLLMInt32):TPasLLMDouble;
var Index,Rest,PulsesLeft,PreviousPulses,Magnitude:TPasLLMInt32;
    Code,Total,Count:TPasLLMUInt64;
    Negative:boolean;
begin
 result:=0.0;
 Total:=PasLLMOpusCELTCodewordCounts[aN,aK];
 if Total>TPasLLMUInt64($ffffffff) then begin
  Total:=TPasLLMUInt64($ffffffff);
 end;
 if Total>=2 then begin
  Code:=fDecoder.DecodeUInt(TPasLLMUInt32(Total));
 end else begin
  Code:=0;
 end;
 PulsesLeft:=aK;
 for Index:=0 to aN-1 do begin
  Rest:=aN-Index;
  if PulsesLeft=0 then begin
   fPulseVector[Index]:=0;
   continue;
  end;
  Count:=(PasLLMOpusCELTCodewordCounts[Rest-1,PulsesLeft]+PasLLMOpusCELTCodewordCounts[Rest,PulsesLeft]) shr 1;
  Negative:=Code>=Count;
  if Negative then begin
   dec(Code,Count);
  end;
  PreviousPulses:=PulsesLeft;
  dec(Count,PasLLMOpusCELTCodewordCounts[Rest-1,PulsesLeft]);
  while (Count>Code) and (PulsesLeft>0) do begin
   dec(PulsesLeft);
   dec(Count,PasLLMOpusCELTCodewordCounts[Rest-1,PulsesLeft]);
  end;
  Magnitude:=PreviousPulses-PulsesLeft;
  if Negative then begin
   fPulseVector[Index]:=-Magnitude;
  end else begin
   fPulseVector[Index]:=Magnitude;
  end;
  if Count<=Code then begin
   dec(Code,Count);
  end else begin
   Code:=0;
  end;
  result:=result+(Magnitude*Magnitude);
 end;
end;

// The pulses of a partition decoded, scaled to aGain over their norm and rotated back by the spreading; the mask of
// the blocks with pulses returned
function TPasLLMOpusCELTDecoder.AlgebraicUnquantize(const aX:PPasLLMOpusCELTDoubleArray;const aN,aK,aBlocks:TPasLLMInt32;
                                                    const aGain:TPasLLMDouble):TPasLLMUInt32;
var Index:TPasLLMInt32;
    Energy,Gain:TPasLLMDouble;
begin
 Energy:=DecodePulses(aN,aK);
 Gain:=aGain/sqrt(Energy);
 for Index:=0 to aN-1 do begin
  aX^[Index]:=Gain*fPulseVector[Index];
 end;
 PasLLMOpusCELTExpRotation(aX,aN,-1,aBlocks,aK,fSpread);
 result:=CELTExtractCollapseMask(@fPulseVector[0],aN,aBlocks);
end;

// A band of one bin: its sign, of one channel or both
function TPasLLMOpusCELTDecoder.QuantizeBandN1(const aX,aY,aLowbandOut:PPasLLMOpusCELTDoubleArray):TPasLLMUInt32;
var Channel:TPasLLMInt32;
    Target:PPasLLMOpusCELTDoubleArray;
    Sign:TPasLLMUInt32;
begin
 Target:=aX;
 for Channel:=0 to Ord(assigned(aY)) do begin
  Sign:=0;
  if fRemainingBits>=(1 shl PasLLMOpusCELTBitResolution) then begin
   Sign:=fDecoder.DecodeBits(1);
   dec(fRemainingBits,1 shl PasLLMOpusCELTBitResolution);
  end;
  if Sign<>0 then begin
   Target^[0]:=-1.0;
  end else begin
   Target^[0]:=1.0;
  end;
  Target:=aY;
 end;
 if assigned(aLowbandOut) then begin
  aLowbandOut^[0]:=aX^[0];
 end;
 result:=1;
end;

// The angle between the halves of a split or between mid and side of a stereo band, its bits taken off aBits: the
// cosine and sine in Q15, the bias of the bits towards one half, the angle in 1/16384 of pi/2
procedure TPasLLMOpusCELTDecoder.ComputeTheta(const aN:TPasLLMInt32;var aBits:TPasLLMInt32;const aBlocks,aBlocks0,aLM:TPasLLMInt32;
                                              const aStereo:boolean;var aFill:TPasLLMUInt32;out aInvert:boolean;
                                              out aMid,aSide,aDelta,aTheta,aQAlloc:TPasLLMInt32);
var PulseCap,Offset,Steps,Tell,Half,Value:TPasLLMInt32;
    Total,Symbol,Low,High,Size:TPasLLMUInt32;
begin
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
 Tell:=fDecoder.TellFrac;
 aTheta:=0;
 aInvert:=false;
 if Steps<>1 then begin

  // A step for stereo, uniform for a split of blocks in time, a triangle otherwise
  if aStereo and (aN>2) then begin
   Half:=Steps div 2;
   Total:=TPasLLMUInt32((3*(Half+1))+Half);
   Symbol:=fDecoder.Decode(Total);
   if Symbol<TPasLLMUInt32((Half+1)*3) then begin
    Value:=Symbol div 3;
   end else begin
    Value:=(Half+1)+TPasLLMInt32(Symbol-TPasLLMUInt32((Half+1)*3));
   end;
   if Value<=Half then begin
    Low:=3*Value;
    High:=3*(Value+1);
   end else begin
    Low:=TPasLLMUInt32(((Value-1)-Half)+((Half+1)*3));
    High:=TPasLLMUInt32((Value-Half)+((Half+1)*3));
   end;
   fDecoder.Update(Low,High,Total);
   aTheta:=Value;
  end else if (aBlocks0>1) or aStereo then begin
   aTheta:=fDecoder.DecodeUInt(Steps+1);
  end else begin
   Half:=Steps shr 1;
   Total:=TPasLLMUInt32((Half+1)*(Half+1));
   Symbol:=fDecoder.Decode(Total);
   if Symbol<TPasLLMUInt32((Half*(Half+1)) shr 1) then begin
    aTheta:=(CELTIntegerSquareRoot((8*Symbol)+1)-1) shr 1;
    Size:=aTheta+1;
    Low:=TPasLLMUInt32((aTheta*(aTheta+1)) shr 1);
   end else begin
    aTheta:=((2*(Steps+1))-TPasLLMInt32(CELTIntegerSquareRoot((8*((Total-Symbol)-1))+1))) shr 1;
    Size:=TPasLLMUInt32((Steps+1)-aTheta);
    Low:=Total-TPasLLMUInt32((((Steps+1)-aTheta)*((Steps+2)-aTheta)) shr 1);
   end;
   fDecoder.Update(Low,Low+Size,Total);
  end;
  aTheta:=(aTheta*16384) div Steps;

 end else if aStereo then begin
  if (aBits>(2 shl PasLLMOpusCELTBitResolution)) and (fRemainingBits>(2 shl PasLLMOpusCELTBitResolution)) then begin
   aInvert:=fDecoder.DecodeBitLogP(2);
  end;
  if fDisableInversion then begin
   aInvert:=false;
  end;
 end;
 aQAlloc:=fDecoder.TellFrac-Tell;
 dec(aBits,aQAlloc);

 // The gains of the halves and the bias of their bits
 if aTheta=0 then begin
  aMid:=32767;
  aSide:=0;
  aFill:=aFill and ((TPasLLMUInt32(1) shl aBlocks)-1);
  aDelta:=-16384;
 end else if aTheta=16384 then begin
  aMid:=0;
  aSide:=32767;
  aFill:=aFill and (((TPasLLMUInt32(1) shl aBlocks)-1) shl aBlocks);
  aDelta:=16384;
 end else begin
  aMid:=PasLLMOpusCELTBitExactCos(aTheta);
  aSide:=PasLLMOpusCELTBitExactCos(16384-aTheta);
  aDelta:=PasLLMOpusCELTFracMul16((aN-1) shl 7,PasLLMOpusCELTBitExactLog2Tan(aSide,aMid));
 end;

end;

// A partition: split in two halves with their angle where its bits exceed what one codebook can take, otherwise its
// pulses, or, without pulses, the folded band below or noise; the mask of the blocks with energy returned
function TPasLLMOpusCELTDecoder.QuantizePartition(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32;
                                                  const aLowband:PPasLLMOpusCELTDoubleArray;const aLM:TPasLLMInt32;const aGain:TPasLLMDouble;
                                                  const aFill:TPasLLMUInt32):TPasLLMUInt32;
var Cache:PPasLLMOpusCELTByteArray;
    HalfLength,LM,Blocks,Bits,Mid,Side,Delta,Theta,QAlloc,MidBits,SideBits,Rebalance,Pulses,CurrentBits,PulseCount,Index:TPasLLMInt32;
    Fill,Mask:TPasLLMUInt32;
    Invert:boolean;
    MidGain,SideGain:TPasLLMDouble;
    SecondHalf,NextLowband:PPasLLMOpusCELTDoubleArray;
begin
 result:=0;
 Fill:=aFill;
 Cache:=@PasLLMOpusCELTCacheBits[PasLLMOpusCELTCacheIndices[aLM+1,fBand]];
 if (aLM<>-1) and (aBits>(Cache^[Cache^[0]]+12)) and (aN>2) then begin

  // The split
  HalfLength:=aN shr 1;
  SecondHalf:=@aX^[HalfLength];
  LM:=aLM-1;
  Blocks:=aBlocks;
  if Blocks=1 then begin
   Fill:=(Fill and 1) or (Fill shl 1);
  end;
  Blocks:=(Blocks+1) shr 1;
  Bits:=aBits;
  ComputeTheta(HalfLength,Bits,Blocks,aBlocks,LM,false,Fill,Invert,Mid,Side,Delta,Theta,QAlloc);
  MidGain:=Mid/32768.0;
  SideGain:=Side/32768.0;
  if (aBlocks>1) and ((Theta and $3fff)<>0) then begin
   if Theta>8192 then begin
    dec(Delta,PasLLMAudioShiftRight32(Delta,4-LM));
   end else begin
    Delta:=Min(0,Delta+((HalfLength shl PasLLMOpusCELTBitResolution) shr (5-LM)));
   end;
  end;
  MidBits:=Max(0,Min(Bits,(Bits-Delta) div 2));
  SideBits:=Bits-MidBits;
  dec(fRemainingBits,QAlloc);
  if assigned(aLowband) then begin
   NextLowband:=@aLowband^[HalfLength];
  end else begin
   NextLowband:=nil;
  end;
  Rebalance:=fRemainingBits;
  if MidBits>=SideBits then begin
   result:=QuantizePartition(aX,HalfLength,MidBits,Blocks,aLowband,LM,aGain*MidGain,Fill);
   Rebalance:=MidBits-(Rebalance-fRemainingBits);
   if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>0) then begin
    inc(SideBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
   end;
   result:=result or
           (QuantizePartition(SecondHalf,HalfLength,SideBits,Blocks,NextLowband,LM,aGain*SideGain,Fill shr Blocks) shl (aBlocks shr 1));
  end else begin
   result:=QuantizePartition(SecondHalf,HalfLength,SideBits,Blocks,NextLowband,LM,aGain*SideGain,Fill shr Blocks) shl (aBlocks shr 1);
   Rebalance:=SideBits-(Rebalance-fRemainingBits);
   if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>16384) then begin
    inc(MidBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
   end;
   result:=result or QuantizePartition(aX,HalfLength,MidBits,Blocks,aLowband,LM,aGain*MidGain,Fill);
  end;
  exit;

 end;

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
  PulseCount:=PasLLMOpusCELTGetPulses(Pulses);
  result:=AlgebraicUnquantize(aX,aN,PulseCount,aBlocks,aGain);
  exit;
 end;

 // No pulses: the band folded from below with noise 48 dB down, noise alone, or nothing
 Mask:=(TPasLLMUInt32(1) shl aBlocks)-1;
 Fill:=Fill and Mask;
 if Fill=0 then begin
  for Index:=0 to aN-1 do begin
   aX^[Index]:=0.0;
  end;
  result:=0;
  exit;
 end;
 if assigned(aLowband) then begin
  for Index:=0 to aN-1 do begin
   fSeed:=CELTRandom(fSeed);
   if (fSeed and $8000)<>0 then begin
    aX^[Index]:=aLowband^[Index]+(1.0/256.0);
   end else begin
    aX^[Index]:=aLowband^[Index]-(1.0/256.0);
   end;
  end;
  result:=Fill;
 end else begin
  for Index:=0 to aN-1 do begin
   fSeed:=CELTRandom(fSeed);
   aX^[Index]:=PasLLMAudioShiftRight32(TPasLLMInt32(fSeed),20);
  end;
  result:=Mask;
 end;
 CELTRenormaliseVector(aX,aN,aGain);
end;

// One band of one channel: the band to fold from and the shape brought to the time-frequency resolution of the band by
// Haar transforms, the blocks of a transient one after the other, decoded as a partition and brought back; what it
// leaves for the folding of the bands above at aLowbandOut
function TPasLLMOpusCELTDecoder.QuantizeBand(const aX:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32;
                                             const aLowband:PPasLLMOpusCELTDoubleArray;const aLM:TPasLLMInt32;
                                             const aLowbandOut:PPasLLMOpusCELTDoubleArray;const aGain:TPasLLMDouble;
                                             const aLowbandScratch:PPasLLMOpusCELTDoubleArray;const aFill:TPasLLMUInt32):TPasLLMUInt32;
var N0,NB,NB0,Blocks,Blocks0,TimeDivide,Recombine,TFChange,Level,Index:TPasLLMInt32;
    Fill:TPasLLMUInt32;
    LongBlocks:boolean;
    Lowband:PPasLLMOpusCELTDoubleArray;
    Scale:TPasLLMDouble;
begin
 if aN=1 then begin
  result:=QuantizeBandN1(aX,nil,aLowbandOut);
  exit;
 end;
 N0:=aN;
 Blocks:=aBlocks;
 Blocks0:=aBlocks;
 LongBlocks:=Blocks0=1;
 NB:=aN div Blocks;
 TimeDivide:=0;
 Recombine:=0;
 TFChange:=fTFChange;
 Fill:=aFill;
 Lowband:=aLowband;
 if TFChange>0 then begin
  Recombine:=TFChange;
 end;

 // The band to fold from copied where it is changed
 if assigned(aLowbandScratch) and assigned(Lowband) and ((Recombine<>0) or (((NB and 1)=0) and (TFChange<0)) or (Blocks0>1)) then begin
  Move(Lowband^[0],aLowbandScratch^[0],aN*SizeOf(TPasLLMDouble));
  Lowband:=aLowbandScratch;
 end;

 // The frequency resolution raised
 for Level:=0 to Recombine-1 do begin
  if assigned(Lowband) then begin
   PasLLMOpusCELTHaar1(Lowband,aN shr Level,1 shl Level);
  end;
  Fill:=CELTBitInterleaveTable[Fill and $f] or (CELTBitInterleaveTable[(Fill shr 4) and $f] shl 2);
 end;
 Blocks:=Blocks shr Recombine;
 NB:=NB shl Recombine;

 // The time resolution raised
 while ((NB and 1)=0) and (TFChange<0) do begin
  if assigned(Lowband) then begin
   PasLLMOpusCELTHaar1(Lowband,NB,Blocks);
  end;
  Fill:=Fill or (Fill shl Blocks);
  Blocks:=Blocks shl 1;
  NB:=NB shr 1;
  inc(TimeDivide);
  inc(TFChange);
 end;
 Blocks0:=Blocks;
 NB0:=NB;

 // The samples in the order of time instead of frequency
 if (Blocks0>1) and assigned(Lowband) then begin
  PasLLMOpusCELTDeinterleave(Lowband,@fReordered[0],NB shr Recombine,Blocks0 shl Recombine,LongBlocks);
 end;
 result:=QuantizePartition(aX,aN,aBits,Blocks,Lowband,aLM,aGain,Fill);

 // Back to the order of frequency and to the resolution of the band
 if Blocks0>1 then begin
  PasLLMOpusCELTInterleave(aX,@fReordered[0],NB shr Recombine,Blocks0 shl Recombine,LongBlocks);
 end;
 NB:=NB0;
 Blocks:=Blocks0;
 for Level:=0 to TimeDivide-1 do begin
  Blocks:=Blocks shr 1;
  NB:=NB shl 1;
  result:=result or (result shr Blocks);
  PasLLMOpusCELTHaar1(aX,NB,Blocks);
 end;
 for Level:=0 to Recombine-1 do begin
  result:=CELTBitDeinterleaveTable[result and $f];
  PasLLMOpusCELTHaar1(aX,N0 shr Level,1 shl Level);
 end;
 Blocks:=Blocks shl Recombine;

 // Scaled for the folding of the bands above
 if assigned(aLowbandOut) then begin
  Scale:=sqrt(N0);
  for Index:=0 to N0-1 do begin
   aLowbandOut^[Index]:=Scale*aX^[Index];
  end;
 end;
 result:=result and ((TPasLLMUInt32(1) shl Blocks)-1);
end;

// One band of two channels: the angle between mid and side, the two decoded (the one with more bits first, a band of
// two bins with the side as one bit of sign), then back into left and right
function TPasLLMOpusCELTDecoder.QuantizeBandStereo(const aX,aY:PPasLLMOpusCELTDoubleArray;const aN,aBits,aBlocks:TPasLLMInt32;
                                                   const aLowband:PPasLLMOpusCELTDoubleArray;const aLM:TPasLLMInt32;
                                                   const aLowbandOut,aLowbandScratch:PPasLLMOpusCELTDoubleArray;
                                                   const aFill:TPasLLMUInt32):TPasLLMUInt32;
var Bits,Mid,Side,Delta,Theta,QAlloc,MidBits,SideBits,Rebalance,Index:TPasLLMInt32;
    Fill,OriginalFill,SignBit:TPasLLMUInt32;
    Invert,Swapped:boolean;
    MidGain,SideGain,Sign,Value:TPasLLMDouble;
    X2,Y2:PPasLLMOpusCELTDoubleArray;
begin
 if aN=1 then begin
  result:=QuantizeBandN1(aX,aY,aLowbandOut);
  exit;
 end;
 OriginalFill:=aFill;
 Fill:=aFill;
 Bits:=aBits;
 ComputeTheta(aN,Bits,aBlocks,aBlocks,aLM,true,Fill,Invert,Mid,Side,Delta,Theta,QAlloc);
 MidGain:=Mid/32768.0;
 SideGain:=Side/32768.0;
 if aN=2 then begin

  // Two bins: the side is the mid turned by a quarter, its sign one bit
  MidBits:=Bits;
  SideBits:=0;
  if (Theta<>0) and (Theta<>16384) then begin
   SideBits:=1 shl PasLLMOpusCELTBitResolution;
  end;
  dec(MidBits,SideBits);
  Swapped:=Theta>8192;
  dec(fRemainingBits,QAlloc+SideBits);
  if Swapped then begin
   X2:=aY;
   Y2:=aX;
  end else begin
   X2:=aX;
   Y2:=aY;
  end;
  SignBit:=0;
  if SideBits<>0 then begin
   SignBit:=fDecoder.DecodeBits(1);
  end;
  Sign:=1.0-(2.0*SignBit);
  result:=QuantizeBand(X2,aN,MidBits,aBlocks,aLowband,aLM,aLowbandOut,1.0,aLowbandScratch,OriginalFill);
  Y2^[0]:=-Sign*X2^[1];
  Y2^[1]:=Sign*X2^[0];
  aX^[0]:=MidGain*aX^[0];
  aX^[1]:=MidGain*aX^[1];
  aY^[0]:=SideGain*aY^[0];
  aY^[1]:=SideGain*aY^[1];
  Value:=aX^[0];
  aX^[0]:=Value-aY^[0];
  aY^[0]:=Value+aY^[0];
  Value:=aX^[1];
  aX^[1]:=Value-aY^[1];
  aY^[1]:=Value+aY^[1];

 end else begin

  // The split between mid and side, the side never folded
  MidBits:=Max(0,Min(Bits,(Bits-Delta) div 2));
  SideBits:=Bits-MidBits;
  dec(fRemainingBits,QAlloc);
  Rebalance:=fRemainingBits;
  if MidBits>=SideBits then begin
   result:=QuantizeBand(aX,aN,MidBits,aBlocks,aLowband,aLM,aLowbandOut,1.0,aLowbandScratch,Fill);
   Rebalance:=MidBits-(Rebalance-fRemainingBits);
   if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>0) then begin
    inc(SideBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
   end;
   result:=result or QuantizeBand(aY,aN,SideBits,aBlocks,nil,aLM,nil,SideGain,nil,Fill shr aBlocks);
  end else begin
   result:=QuantizeBand(aY,aN,SideBits,aBlocks,nil,aLM,nil,SideGain,nil,Fill shr aBlocks);
   Rebalance:=SideBits-(Rebalance-fRemainingBits);
   if (Rebalance>(3 shl PasLLMOpusCELTBitResolution)) and (Theta<>16384) then begin
    inc(MidBits,Rebalance-(3 shl PasLLMOpusCELTBitResolution));
   end;
   result:=result or QuantizeBand(aX,aN,MidBits,aBlocks,aLowband,aLM,aLowbandOut,1.0,aLowbandScratch,Fill);
  end;

 end;

 // Back into left and right
 if aN<>2 then begin
  CELTStereoMerge(aX,aY,MidGain,aN);
 end;
 if Invert then begin
  for Index:=0 to aN-1 do begin
   aY^[Index]:=-aY^[Index];
  end;
 end;
end;

// The shapes of all bands (section 4.3.4) into fShapes, one channel after the other: the bits of each band from its
// allocation and the balance carried, the band to fold from, dual stereo up to the intensity band
procedure TPasLLMOpusCELTDecoder.QuantizeAllBands(const aStreamChannels:TPasLLMInt32;const aCollapseMasks:PPasLLMUInt32;
                                                  const aAllocation:TPasLLMOpusCELTAllocation;const aShortBlocks:boolean;
                                                  const aTFResolutions:TPasLLMOpusCELTBandIntegers;const aTotalBits,aLM:TPasLLMInt32);
var BlockCount,Blocks,NormOffset,NormLength,Band,Start,EndBand,Width,Tell,Balance,Remaining,Bits,CurrentBalance,EffectiveLowband,
    FoldStart,FoldEnd,FoldIndex,Index,N1,N2,FrameSize,LowbandOffset:TPasLLMInt32;
    XMask,YMask:TPasLLMUInt32;
    DualStereo,Last,UpdateLowband:boolean;
    ShapeX,ShapeY,Norm,Norm2,LowbandScratch,Lowband,Lowband2,LowbandOut,LowbandOut2:PPasLLMOpusCELTDoubleArray;
    Masks:PPasLLMOpusCELTMaskArray;
begin
 BlockCount:=1 shl aLM;
 FrameSize:=PasLLMOpusCELTShortBlockSize shl aLM;
 if aShortBlocks then begin
  Blocks:=BlockCount;
 end else begin
  Blocks:=1;
 end;
 Start:=aAllocation.StartBand;
 EndBand:=aAllocation.EndBand;
 NormOffset:=BlockCount*PasLLMOpusCELTBandEdges[Start];
 NormLength:=(BlockCount*PasLLMOpusCELTBandEdges[PasLLMOpusCELTCountBands-1])-NormOffset;
 Norm:=@fNorm[0];
 Norm2:=@fNorm[NormLength];
 LowbandScratch:=@fShapes[BlockCount*PasLLMOpusCELTBandEdges[PasLLMOpusCELTCountBands-1]];
 Masks:=PPasLLMOpusCELTMaskArray(aCollapseMasks);
 Balance:=aAllocation.Balance;
 DualStereo:=aAllocation.DualStereo;
 fIntensity:=aAllocation.Intensity;
 LowbandOffset:=0;
 UpdateLowband:=true;
 for Band:=Start to EndBand-1 do begin

  fBand:=Band;
  Last:=Band=(EndBand-1);
  ShapeX:=@fShapes[BlockCount*PasLLMOpusCELTBandEdges[Band]];
  if aStreamChannels=2 then begin
   ShapeY:=@fShapes[FrameSize+(BlockCount*PasLLMOpusCELTBandEdges[Band])];
  end else begin
   ShapeY:=nil;
  end;
  Width:=(BlockCount*PasLLMOpusCELTBandEdges[Band+1])-(BlockCount*PasLLMOpusCELTBandEdges[Band]);

  // The bits of the band
  Tell:=fDecoder.TellFrac;
  if Band<>Start then begin
   dec(Balance,Tell);
  end;
  Remaining:=(aTotalBits-Tell)-1;
  fRemainingBits:=Remaining;
  if Band<=(aAllocation.CodedBands-1) then begin
   CurrentBalance:=Balance div Min(3,aAllocation.CodedBands-Band);
   Bits:=Max(0,Min(16383,Min(Remaining+1,aAllocation.Pulses[Band]+CurrentBalance)));
  end else begin
   Bits:=0;
  end;

  // Where the folding starts; the band after the first of the hybrid mode folds from a repetition of part of the
  // first (RFC 8251, section 9)
  if ((((BlockCount*PasLLMOpusCELTBandEdges[Band])-Width)>=(BlockCount*PasLLMOpusCELTBandEdges[Start])) or (Band=(Start+1))) and
     (UpdateLowband or (LowbandOffset=0)) then begin
   LowbandOffset:=Band;
  end;
  if Band=(Start+1) then begin
   N1:=BlockCount*(PasLLMOpusCELTBandEdges[Start+1]-PasLLMOpusCELTBandEdges[Start]);
   N2:=BlockCount*(PasLLMOpusCELTBandEdges[Start+2]-PasLLMOpusCELTBandEdges[Start+1]);
   if N2>N1 then begin
    Move(Norm^[(2*N1)-N2],Norm^[N1],(N2-N1)*SizeOf(TPasLLMDouble));
    if DualStereo then begin
     Move(Norm2^[(2*N1)-N2],Norm2^[N1],(N2-N1)*SizeOf(TPasLLMDouble));
    end;
   end;
  end;
  fTFChange:=aTFResolutions[Band];
  if Last then begin
   LowbandScratch:=nil;
  end;

  // The masks of the blocks of the bands folded from
  EffectiveLowband:=-1;
  if (LowbandOffset<>0) and ((fSpread<>PasLLMOpusCELTSpreadAggressive) or (Blocks>1) or (fTFChange<0)) then begin
   EffectiveLowband:=Max(0,((BlockCount*PasLLMOpusCELTBandEdges[LowbandOffset])-NormOffset)-Width);
   FoldStart:=LowbandOffset;
   repeat
    dec(FoldStart);
   until (BlockCount*PasLLMOpusCELTBandEdges[FoldStart])<=(EffectiveLowband+NormOffset);
   FoldEnd:=LowbandOffset-1;
   repeat
    inc(FoldEnd);
   until not ((FoldEnd<Band) and ((BlockCount*PasLLMOpusCELTBandEdges[FoldEnd])<((EffectiveLowband+NormOffset)+Width)));
   XMask:=0;
   YMask:=0;
   FoldIndex:=FoldStart;
   repeat
    XMask:=XMask or Masks^[FoldIndex*aStreamChannels];
    YMask:=YMask or Masks^[((FoldIndex*aStreamChannels)+aStreamChannels)-1];
    inc(FoldIndex);
   until FoldIndex>=FoldEnd;
  end else begin
   XMask:=(TPasLLMUInt32(1) shl Blocks)-1;
   YMask:=XMask;
  end;

  // Dual stereo ends at the intensity band, whose folding then comes from the mean of the channels
  if DualStereo and (Band=fIntensity) then begin
   DualStereo:=false;
   for Index:=0 to ((BlockCount*PasLLMOpusCELTBandEdges[Band])-NormOffset)-1 do begin
    Norm^[Index]:=0.5*(Norm^[Index]+Norm2^[Index]);
   end;
  end;
  if EffectiveLowband>=0 then begin
   Lowband:=@Norm^[EffectiveLowband];
   Lowband2:=@Norm2^[EffectiveLowband];
  end else begin
   Lowband:=nil;
   Lowband2:=nil;
  end;
  if Last then begin
   LowbandOut:=nil;
   LowbandOut2:=nil;
  end else begin
   LowbandOut:=@Norm^[(BlockCount*PasLLMOpusCELTBandEdges[Band])-NormOffset];
   LowbandOut2:=@Norm2^[(BlockCount*PasLLMOpusCELTBandEdges[Band])-NormOffset];
  end;
  if DualStereo then begin
   XMask:=QuantizeBand(ShapeX,Width,Bits div 2,Blocks,Lowband,aLM,LowbandOut,1.0,LowbandScratch,XMask);
   YMask:=QuantizeBand(ShapeY,Width,Bits div 2,Blocks,Lowband2,aLM,LowbandOut2,1.0,LowbandScratch,YMask);
  end else begin
   if assigned(ShapeY) then begin
    XMask:=QuantizeBandStereo(ShapeX,ShapeY,Width,Bits,Blocks,Lowband,aLM,LowbandOut,LowbandScratch,XMask or YMask);
   end else begin
    XMask:=QuantizeBand(ShapeX,Width,Bits,Blocks,Lowband,aLM,LowbandOut,1.0,LowbandScratch,XMask or YMask);
   end;
   YMask:=XMask;
  end;
  Masks^[Band*aStreamChannels]:=XMask and $ff;
  Masks^[((Band*aStreamChannels)+aStreamChannels)-1]:=YMask and $ff;
  inc(Balance,aAllocation.Pulses[Band]+Tell);
  UpdateLowband:=Bits>(Width shl PasLLMOpusCELTBitResolution);

 end;
end;

// Noise into the blocks of transient bands that came out empty (section 4.3.5), at a level from the energies of this
// frame and the two before, the shapes renormalized
procedure TPasLLMOpusCELTDecoder.AntiCollapse(const aStreamChannels,aSize,aLM:TPasLLMInt32;const aCollapseMasks:PPasLLMUInt32;
                                              const aPulses:TPasLLMOpusCELTBandIntegers;const aSeed:TPasLLMUInt32);
var Band,Channel,N0,Depth,Block,Index:TPasLLMInt32;
    Threshold,SquareRoot1,Previous1,Previous2,Difference,Level:TPasLLMDouble;
    Seed:TPasLLMUInt32;
    Renormalize:boolean;
    Shape:PPasLLMOpusCELTDoubleArray;
    Masks:PPasLLMOpusCELTMaskArray;
begin
 Seed:=aSeed;
 Masks:=PPasLLMOpusCELTMaskArray(aCollapseMasks);
 for Band:=fStartBand to fEndBand-1 do begin
  N0:=PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band];
  Depth:=((1+aPulses[Band]) div N0) shr aLM;
  Threshold:=0.5*Power(2.0,-0.125*Depth);
  SquareRoot1:=1.0/sqrt(N0 shl aLM);
  for Channel:=0 to aStreamChannels-1 do begin
   Previous1:=fOldLogEnergies[(Channel*PasLLMOpusCELTCountBands)+Band];
   Previous2:=fOldLogEnergies2[(Channel*PasLLMOpusCELTCountBands)+Band];
   if aStreamChannels=1 then begin
    Previous1:=Max(Previous1,fOldLogEnergies[PasLLMOpusCELTCountBands+Band]);
    Previous2:=Max(Previous2,fOldLogEnergies2[PasLLMOpusCELTCountBands+Band]);
   end;
   Difference:=Max(0.0,fOldBandEnergies[(Channel*PasLLMOpusCELTCountBands)+Band]-Min(Previous1,Previous2));
   Level:=2.0*Power(2.0,-Difference);
   if aLM=3 then begin
    Level:=Level*1.41421356;
   end;
   Level:=Min(Threshold,Level)*SquareRoot1;
   Shape:=@fShapes[(Channel*aSize)+(PasLLMOpusCELTBandEdges[Band] shl aLM)];
   Renormalize:=false;
   for Block:=0 to (1 shl aLM)-1 do begin
    if (Masks^[(Band*aStreamChannels)+Channel] and (TPasLLMUInt32(1) shl Block))=0 then begin
     for Index:=0 to N0-1 do begin
      Seed:=CELTRandom(Seed);
      if (Seed and $8000)<>0 then begin
       Shape^[(Index shl aLM)+Block]:=Level;
      end else begin
       Shape^[(Index shl aLM)+Block]:=-Level;
      end;
     end;
     Renormalize:=true;
    end;
   end;
   if Renormalize then begin
    CELTRenormaliseVector(Shape,N0 shl aLM,1.0);
   end;
  end;
 end;
end;

// The shapes times the energies of their bands into bins; nothing above the last band
procedure TPasLLMOpusCELTDecoder.DenormaliseBands(const aX,aFrequencies:PPasLLMOpusCELTDoubleArray;const aEnergies:PPasLLMDouble;
                                                  const aEndBand,aBlocks:TPasLLMInt32;const aSilence:boolean);
var Band,Index,Bound,Start,EndBand,FrameSize:TPasLLMInt32;
    Gain:TPasLLMDouble;
    Energies:PPasLLMOpusCELTDoubleArray;
begin
 Energies:=PPasLLMOpusCELTDoubleArray(aEnergies);
 FrameSize:=aBlocks*PasLLMOpusCELTShortBlockSize;
 Start:=fStartBand;
 EndBand:=aEndBand;
 Bound:=aBlocks*PasLLMOpusCELTBandEdges[EndBand];
 if aSilence then begin
  Bound:=0;
  Start:=0;
  EndBand:=0;
 end;
 for Index:=0 to (aBlocks*PasLLMOpusCELTBandEdges[Start])-1 do begin
  aFrequencies^[Index]:=0.0;
 end;
 for Band:=Start to EndBand-1 do begin
  Gain:=Power(2.0,Min(32.0,Energies^[Band]+PasLLMOpusCELTEnergyMeans[Band]));
  for Index:=aBlocks*PasLLMOpusCELTBandEdges[Band] to (aBlocks*PasLLMOpusCELTBandEdges[Band+1])-1 do begin
   aFrequencies^[Index]:=aX^[Index]*Gain;
  end;
 end;
 for Index:=Bound to FrameSize-1 do begin
  aFrequencies^[Index]:=0.0;
 end;
end;

// The bins of the frame into the decode memory by the inverse transforms: a mono stream to both channels, a stereo one
// to a mono decoder as the mean of its channels
procedure TPasLLMOpusCELTDecoder.Synthesis(const aStreamChannels,aFrameSize,aEndBand,aLM:TPasLLMInt32;const aTransient,aSilence:boolean);
var Channel,Count,BlockSize,Shift,Block,Index,BlockCount,Offset:TPasLLMInt32;
    Transform:TPasLLMOpusCELTInverseMDCT;
begin
 BlockCount:=1 shl aLM;
 if aTransient then begin
  Count:=BlockCount;
  BlockSize:=PasLLMOpusCELTShortBlockSize;
  Shift:=PasLLMOpusCELTMaximumLM;
 end else begin
  Count:=1;
  BlockSize:=PasLLMOpusCELTShortBlockSize shl aLM;
  Shift:=PasLLMOpusCELTMaximumLM-aLM;
 end;
 Transform:=fInverseMDCTs[Shift];
 Offset:=PasLLMOpusCELTDecodeBufferSize-aFrameSize;
 if (fChannels=2) and (aStreamChannels=1) then begin
  DenormaliseBands(@fShapes[0],@fFrequencies[0],@fOldBandEnergies[0],aEndBand,BlockCount,aSilence);
  for Channel:=0 to 1 do begin
   for Block:=0 to Count-1 do begin
    Transform.Backward(@fFrequencies[Block],Count,@fDecodeMemory[Channel][Offset+(BlockSize*Block)],@fWindow[0],PasLLMOpusCELTOverlap);
   end;
  end;
 end else if (fChannels=1) and (aStreamChannels=2) then begin
  DenormaliseBands(@fShapes[0],@fFrequencies[0],@fOldBandEnergies[0],aEndBand,BlockCount,aSilence);
  DenormaliseBands(@fShapes[aFrameSize],@fFrequencies2[0],@fOldBandEnergies[PasLLMOpusCELTCountBands],aEndBand,BlockCount,aSilence);
  for Index:=0 to aFrameSize-1 do begin
   fFrequencies[Index]:=0.5*(fFrequencies[Index]+fFrequencies2[Index]);
  end;
  for Block:=0 to Count-1 do begin
   Transform.Backward(@fFrequencies[Block],Count,@fDecodeMemory[0][Offset+(BlockSize*Block)],@fWindow[0],PasLLMOpusCELTOverlap);
  end;
 end else begin
  for Channel:=0 to fChannels-1 do begin
   DenormaliseBands(@fShapes[Channel*aFrameSize],@fFrequencies[0],@fOldBandEnergies[Channel*PasLLMOpusCELTCountBands],aEndBand,BlockCount,
                    aSilence);
   for Block:=0 to Count-1 do begin
    Transform.Backward(@fFrequencies[Block],Count,@fDecodeMemory[Channel][Offset+(BlockSize*Block)],@fWindow[0],PasLLMOpusCELTOverlap);
   end;
  end;
 end;
end;

// The comb filter of the post-filter (section 4.3.7.1) in place over aCount samples at aBuffer, reading the history
// before it: the old parameters cross-faded into the new ones over the overlap by the window squared, the new ones
// alone after it
procedure TPasLLMOpusCELTDecoder.CombFilter(const aBuffer:PPasLLMOpusCELTDoubleArray;const aOldPeriod,aNewPeriod,aCount:TPasLLMInt32;
                                            const aOldGain,aNewGain:TPasLLMDouble;const aOldTapset,aNewTapset:TPasLLMInt32);
var OldPeriod,NewPeriod,Overlap,Index:TPasLLMInt32;
    G00,G01,G02,G10,G11,G12,X0,X1,X2,X3,X4,Weight,Rest:TPasLLMDouble;
    Buffer:PPasLLMOpusCELTDoubleArray;
begin
 if (aOldGain=0.0) and (aNewGain=0.0) then begin
  exit;
 end;
 Buffer:=aBuffer;
 OldPeriod:=Max(aOldPeriod,PasLLMOpusCELTCombMinimumPeriod);
 NewPeriod:=Max(aNewPeriod,PasLLMOpusCELTCombMinimumPeriod);
 G00:=aOldGain*PasLLMOpusCELTCombTaps[aOldTapset,0];
 G01:=aOldGain*PasLLMOpusCELTCombTaps[aOldTapset,1];
 G02:=aOldGain*PasLLMOpusCELTCombTaps[aOldTapset,2];
 G10:=aNewGain*PasLLMOpusCELTCombTaps[aNewTapset,0];
 G11:=aNewGain*PasLLMOpusCELTCombTaps[aNewTapset,1];
 G12:=aNewGain*PasLLMOpusCELTCombTaps[aNewTapset,2];
 X1:=Buffer^[1-NewPeriod];
 X2:=Buffer^[-NewPeriod];
 X3:=Buffer^[(-NewPeriod)-1];
 X4:=Buffer^[(-NewPeriod)-2];
 if (aOldGain=aNewGain) and (OldPeriod=NewPeriod) and (aOldTapset=aNewTapset) then begin
  Overlap:=0;
 end else begin
  Overlap:=Min(PasLLMOpusCELTOverlap,aCount);
 end;

 // The cross-fade
 for Index:=0 to Overlap-1 do begin
  X0:=Buffer^[(Index-NewPeriod)+2];
  Weight:=fWindow[Index]*fWindow[Index];
  Rest:=1.0-Weight;
  Buffer^[Index]:=(((((Buffer^[Index]+
                       ((Rest*G00)*Buffer^[Index-OldPeriod]))+
                      ((Rest*G01)*(Buffer^[(Index-OldPeriod)+1]+Buffer^[(Index-OldPeriod)-1])))+
                     ((Rest*G02)*(Buffer^[(Index-OldPeriod)+2]+Buffer^[(Index-OldPeriod)-2])))+
                    ((Weight*G10)*X2))+
                   ((Weight*G11)*(X1+X3)))+
                  ((Weight*G12)*(X0+X4));
  X4:=X3;
  X3:=X2;
  X2:=X1;
  X1:=X0;
 end;
 if aNewGain=0.0 then begin
  exit;
 end;

 // The constant filter for the rest
 for Index:=Overlap to aCount-1 do begin
  X0:=Buffer^[(Index-NewPeriod)+2];
  Buffer^[Index]:=((Buffer^[Index]+(G10*X2))+(G11*(X1+X3)))+(G12*(X0+X4));
  X4:=X3;
  X3:=X2;
  X2:=X1;
  X1:=X0;
 end;
end;

// The pre-emphasis taken off the frame in the decode memory into the output, at full scale 1
procedure TPasLLMOpusCELTDecoder.Deemphasis(const aFrameSize:TPasLLMInt32;const aOutput:PPasLLMDouble;const aAccumulate:boolean);
var Channel,Index,Offset:TPasLLMInt32;
    Memory,Value:TPasLLMDouble;
    Output:PPasLLMOpusCELTDoubleArray;
    Source:TPasLLMOpusCELTValues;
begin
 Output:=PPasLLMOpusCELTDoubleArray(aOutput);
 Offset:=PasLLMOpusCELTDecodeBufferSize-aFrameSize;
 for Channel:=0 to fChannels-1 do begin
  Source:=fDecodeMemory[Channel];
  Memory:=fPreemphasisMemory[Channel];
  for Index:=0 to aFrameSize-1 do begin
   Value:=Source[Offset+Index]+Memory;
   Memory:=PasLLMOpusCELTPreemphasisCoefficient*Value;
   if aAccumulate then begin
    Output^[(Index*fChannels)+Channel]:=Output^[(Index*fChannels)+Channel]+(Value*(1.0/32768.0));
   end else begin
    Output^[(Index*fChannels)+Channel]:=Value*(1.0/32768.0);
   end;
  end;
  fPreemphasisMemory[Channel]:=Memory;
 end;
end;

// The period of the pitch of the mixed history, by the normalized correlation of its last 512 samples with those one
// period before
function TPasLLMOpusCELTDecoder.FindPitch:TPasLLMInt32;
const Count=512;
var Lag,Index,Base:TPasLLMInt32;
    TargetEnergy,Cross,Energy,Score,BestScore:TPasLLMDouble;
    History:PPasLLMOpusCELTDoubleArray;
begin
 History:=@fConcealment[0];
 Base:=PasLLMOpusCELTDecodeBufferSize-Count;
 TargetEnergy:=1e-9;
 for Index:=0 to Count-1 do begin
  TargetEnergy:=TargetEnergy+sqr(History^[Base+Index]);
 end;
 result:=CELTConcealmentPitchMinimum;
 BestScore:=-1e30;
 for Lag:=CELTConcealmentPitchMinimum to CELTConcealmentPitchMaximum do begin
  Cross:=0.0;
  Energy:=1e-9;
  for Index:=0 to Count-1 do begin
   Cross:=Cross+(History^[Base+Index]*History^[(Base+Index)-Lag]);
   Energy:=Energy+sqr(History^[(Base+Index)-Lag]);
  end;
  Score:=Cross/sqrt(TargetEnergy*Energy);
  if Score>BestScore then begin
   BestScore:=Score;
   result:=Lag;
  end;
 end;
end;

// A lost frame concealed: for the first frames of a loss the last period of the pitch repeated with the decay of the
// history and a fade, otherwise noise in the bands at the level of the last frame falling to the background
procedure TPasLLMOpusCELTDecoder.DecodeLost(const aFrameSize,aLM:TPasLLMInt32);
var Channel,Band,Index,Offset,BandLength,Period:TPasLLMInt32;
    Decay,Fade,Gain,Energy0,Energy1:TPasLLMDouble;
    Memory:TPasLLMOpusCELTValues;
    Seed:TPasLLMUInt32;
begin
 if (fLossCount<5) and (fStartBand=0) and (not fSkipPitchConcealment) then begin

  // The pitch of the mixed history, found on the first lost frame
  FillChar(fConcealment[0],PasLLMOpusCELTDecodeBufferSize*SizeOf(TPasLLMDouble),0);
  for Channel:=0 to fChannels-1 do begin
   for Index:=0 to PasLLMOpusCELTDecodeBufferSize-1 do begin
    fConcealment[Index]:=fConcealment[Index]+fDecodeMemory[Channel][Index];
   end;
  end;
  if fLossCount=0 then begin
   Period:=FindPitch;
  end else begin
   Period:=fConcealmentPitch;
  end;
  Period:=Min(Max(Period,CELTConcealmentPitchMinimum),CELTConcealmentPitchMaximum);
  fConcealmentPitch:=Period;
  Fade:=Power(0.8,fLossCount+1);

  // Per channel the last period repeated, decaying as the last two periods did
  for Channel:=0 to fChannels-1 do begin
   Memory:=fDecodeMemory[Channel];
   Energy0:=0.0;
   Energy1:=0.0;
   for Index:=PasLLMOpusCELTDecodeBufferSize-Period to PasLLMOpusCELTDecodeBufferSize-1 do begin
    Energy1:=Energy1+sqr(Memory[Index]);
    Energy0:=Energy0+sqr(Memory[Index-Period]);
   end;
   if Energy0>0.0 then begin
    Decay:=Min(1.0,sqrt(Energy1/Energy0));
   end else begin
    Decay:=0.0;
   end;
   Gain:=1.0;
   for Index:=0 to (aFrameSize+PasLLMOpusCELTOverlap)-1 do begin
    if (Index>0) and ((Index mod Period)=0) then begin
     Gain:=Gain*Decay;
    end;
    fConcealment[Index]:=(Memory[(PasLLMOpusCELTDecodeBufferSize-Period)+(Index mod Period)]*Gain)*Fade;
   end;
   Move(Memory[aFrameSize],Memory[0],((PasLLMOpusCELTDecodeBufferSize-aFrameSize)+(PasLLMOpusCELTOverlap shr 1))*SizeOf(TPasLLMDouble));
   Offset:=PasLLMOpusCELTDecodeBufferSize-aFrameSize;
   Move(fConcealment[0],Memory[Offset],aFrameSize*SizeOf(TPasLLMDouble));
   for Index:=0 to (PasLLMOpusCELTOverlap shr 1)-1 do begin
    Memory[PasLLMOpusCELTDecodeBufferSize+Index]:=(fWindow[Index]*fConcealment[(aFrameSize+(PasLLMOpusCELTOverlap-1))-Index])+
                                                  (fWindow[(PasLLMOpusCELTOverlap-1)-Index]*fConcealment[aFrameSize+Index]);
   end;
  end;

 end else begin

  // The energies falling towards the background, noise in the bands
  if fLossCount=0 then begin
   Decay:=1.5;
  end else begin
   Decay:=0.5;
  end;
  for Channel:=0 to fChannels-1 do begin
   for Band:=fStartBand to fEndBand-1 do begin
    Index:=(Channel*PasLLMOpusCELTCountBands)+Band;
    fOldBandEnergies[Index]:=Max(fBackgroundLogEnergies[Index],fOldBandEnergies[Index]-Decay);
   end;
  end;
  Seed:=fRange;
  for Index:=0 to (fChannels*aFrameSize)-1 do begin
   fShapes[Index]:=0.0;
  end;
  for Channel:=0 to fChannels-1 do begin
   for Band:=fStartBand to fEndBand-1 do begin
    Offset:=(Channel*aFrameSize)+(PasLLMOpusCELTBandEdges[Band] shl aLM);
    BandLength:=(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]) shl aLM;
    for Index:=0 to BandLength-1 do begin
     Seed:=CELTRandom(Seed);
     fShapes[Offset+Index]:=PasLLMAudioShiftRight32(TPasLLMInt32(Seed),20);
    end;
    CELTRenormaliseVector(@fShapes[Offset],BandLength,1.0);
   end;
  end;
  fRange:=Seed;
  for Channel:=0 to fChannels-1 do begin
   Memory:=fDecodeMemory[Channel];
   Move(Memory[aFrameSize],Memory[0],((PasLLMOpusCELTDecodeBufferSize-aFrameSize)+(PasLLMOpusCELTOverlap shr 1))*SizeOf(TPasLLMDouble));
  end;
  Synthesis(fChannels,aFrameSize,fEndBand,aLM,false,false);
  fSkipPitchConcealment:=true;

 end;
 inc(fLossCount);
end;

// One frame read by aDecoder: the parameters, energies, allocation and shapes, the synthesis, the post-filter, and the
// energies kept for the frames after it
procedure TPasLLMOpusCELTDecoder.DecodeFrame(const aDecoder:TPasLLMOpusRangeDecoder;const aLength,aFrameSize,aLM:TPasLLMInt32);
var CodedChannels,BlockCount,TotalBits,Tell,Band,Channel,Index,Octave,QuantizedGain,PostfilterPitch,PostfilterTapset,Width,Quanta,
    LoopLogP,Boost,DynallocLogP,Budget,LogP,Current,Changed,Select,Base,Spread,Bits,AntiCollapseReserve,BitsLeft,EffectiveEnd,Model,
    Value,Fine,Priority,Low,FrameMemory:TPasLLMInt32;
    Silence,Transient,Intra,SelectReserved,AntiCollapseOn,Flag:boolean;
    PostfilterGain,Coefficient,Beta,Quantized,Offset:TPasLLMDouble;
    Previous:TPasLLMOpusCELTChannelNumbers;
    TFResolutions:TPasLLMOpusCELTBandIntegers;
    Allocation:TPasLLMOpusCELTAllocation;
    CollapseMasks:TPasLLMOpusCELTCollapseMasks;
    Memory:TPasLLMOpusCELTValues;
    FrequencyValue,FrequencyLow,FrequencySize,FrequencyHigh:TPasLLMUInt32;
begin
 CodedChannels:=fStreamChannels;
 BlockCount:=1 shl aLM;
 fDecoder:=aDecoder;
 EffectiveEnd:=Min(fEndBand,PasLLMOpusCELTCountBands);
 if fLossCount=0 then begin
  fSkipPitchConcealment:=false;
 end;
 if CodedChannels=1 then begin
  for Band:=0 to PasLLMOpusCELTCountBands-1 do begin
   fOldBandEnergies[Band]:=Max(fOldBandEnergies[Band],fOldBandEnergies[PasLLMOpusCELTCountBands+Band]);
  end;
 end;

 // The silence flag, the post-filter, the transient flag and the intra flag
 TotalBits:=aLength*8;
 Tell:=aDecoder.Tell;
 if Tell>=TotalBits then begin
  Silence:=true;
 end else if Tell=1 then begin
  Silence:=aDecoder.DecodeBitLogP(15);
 end else begin
  Silence:=false;
 end;
 if Silence then begin
  aDecoder.SkipToEnd(TotalBits);
  Tell:=TotalBits;
 end;
 PostfilterGain:=0.0;
 PostfilterPitch:=0;
 PostfilterTapset:=0;
 if (fStartBand=0) and ((Tell+16)<=TotalBits) then begin
  if aDecoder.DecodeBitLogP(1) then begin
   Octave:=aDecoder.DecodeUInt(6);
   PostfilterPitch:=((16 shl Octave)+TPasLLMInt32(aDecoder.DecodeBits(4+Octave)))-1;
   QuantizedGain:=aDecoder.DecodeBits(3);
   if (aDecoder.Tell+2)<=TotalBits then begin
    PostfilterTapset:=aDecoder.DecodeICDF(PasLLMOpusCELTTapsetICDF,2);
   end;
   PostfilterGain:=0.09375*(QuantizedGain+1);
  end;
  Tell:=aDecoder.Tell;
 end;
 if (aLM>0) and ((Tell+3)<=TotalBits) then begin
  Transient:=aDecoder.DecodeBitLogP(3);
  Tell:=aDecoder.Tell;
 end else begin
  Transient:=false;
 end;
 if (Tell+3)<=TotalBits then begin
  Intra:=aDecoder.DecodeBitLogP(3);
 end else begin
  Intra:=false;
 end;

 // The coarse energy (section 4.3.2.1)
 if Intra then begin
  Coefficient:=0.0;
  Beta:=PasLLMOpusCELTBetaIntra;
 end else begin
  Coefficient:=PasLLMOpusCELTPredictionCoefficients[aLM];
  Beta:=PasLLMOpusCELTBetaCoefficients[aLM];
 end;
 Budget:=aDecoder.Storage*8;
 Previous[0]:=0.0;
 Previous[1]:=0.0;
 for Band:=fStartBand to fEndBand-1 do begin
  for Channel:=0 to CodedChannels-1 do begin
   Tell:=aDecoder.Tell;
   if (Budget-Tell)>=15 then begin
    Model:=2*Min(Band,20);
    FrequencySize:=TPasLLMUInt32(PasLLMOpusCELTProbabilityModels[aLM,Intra][Model]) shl 7;
    Value:=0;
    FrequencyValue:=aDecoder.DecodeBinary(15);
    FrequencyLow:=0;
    if FrequencyValue>=FrequencySize then begin
     inc(Value);
     FrequencyLow:=FrequencySize;
     FrequencySize:=TPasLLMUInt32(PasLLMOpusCELTLaplaceFrequency1(TPasLLMInt32(FrequencySize),
                                                                  TPasLLMInt32(PasLLMOpusCELTProbabilityModels[aLM,Intra][Model+1]) shl 6))+
                    PasLLMOpusCELTLaplaceMinimum;
     while (FrequencySize>PasLLMOpusCELTLaplaceMinimum) and (FrequencyValue>=(FrequencyLow+(2*FrequencySize))) do begin
      FrequencySize:=FrequencySize*2;
      inc(FrequencyLow,FrequencySize);
      FrequencySize:=(((FrequencySize-(2*PasLLMOpusCELTLaplaceMinimum))*
                       TPasLLMUInt32(TPasLLMInt32(PasLLMOpusCELTProbabilityModels[aLM,Intra][Model+1]) shl 6)) shr 15)+
                     PasLLMOpusCELTLaplaceMinimum;
      inc(Value);
     end;
     if FrequencySize<=PasLLMOpusCELTLaplaceMinimum then begin
      Low:=(FrequencyValue-FrequencyLow) shr 1;
      inc(Value,Low);
      inc(FrequencyLow,(2*TPasLLMUInt32(Low))*PasLLMOpusCELTLaplaceMinimum);
     end;
     if FrequencyValue<(FrequencyLow+FrequencySize) then begin
      Value:=-Value;
     end else begin
      inc(FrequencyLow,FrequencySize);
     end;
    end;
    FrequencyHigh:=FrequencyLow+FrequencySize;
    if FrequencyHigh>32768 then begin
     FrequencyHigh:=32768;
    end;
    aDecoder.Update(FrequencyLow,FrequencyHigh,32768);
   end else if (Budget-Tell)>=2 then begin
    Value:=aDecoder.DecodeICDF(PasLLMOpusCELTSmallEnergyICDF,2);
    Value:=PasLLMAudioShiftRight32(Value,1) xor (-(Value and 1));
   end else if (Budget-Tell)>=1 then begin
    Value:=-Ord(aDecoder.DecodeBitLogP(1));
   end else begin
    Value:=-1;
   end;
   Quantized:=Value;
   Index:=Band+(Channel*PasLLMOpusCELTCountBands);
   fOldBandEnergies[Index]:=Max(-9.0,fOldBandEnergies[Index]);
   fOldBandEnergies[Index]:=((Coefficient*fOldBandEnergies[Index])+Previous[Channel])+Quantized;
   Previous[Channel]:=(Previous[Channel]+Quantized)-(Beta*Quantized);
  end;
 end;

 // The changes of the time-frequency resolution
 Budget:=aDecoder.Storage*8;
 Tell:=aDecoder.Tell;
 if Transient then begin
  LogP:=2;
  Base:=4;
 end else begin
  LogP:=4;
  Base:=0;
 end;
 SelectReserved:=(aLM>0) and (((Tell+LogP)+1)<=Budget);
 if SelectReserved then begin
  dec(Budget);
 end;
 Current:=0;
 Changed:=0;
 for Band:=0 to PasLLMOpusCELTCountBands-1 do begin
  TFResolutions[Band]:=0;
 end;
 for Band:=fStartBand to fEndBand-1 do begin
  if (Tell+LogP)<=Budget then begin
   Current:=Current xor Ord(aDecoder.DecodeBitLogP(LogP));
   Tell:=aDecoder.Tell;
   Changed:=Changed or Current;
  end;
  TFResolutions[Band]:=Current;
  if Transient then begin
   LogP:=4;
  end else begin
   LogP:=5;
  end;
 end;
 Select:=0;
 if SelectReserved and
    (PasLLMOpusCELTTFSelectTable[aLM,Base+Changed]<>PasLLMOpusCELTTFSelectTable[aLM,(Base+2)+Changed]) then begin
  Select:=Ord(aDecoder.DecodeBitLogP(1));
 end;
 for Band:=fStartBand to fEndBand-1 do begin
  TFResolutions[Band]:=PasLLMOpusCELTTFSelectTable[aLM,(Base+(2*Select))+TFResolutions[Band]];
 end;

 // The spreading, the caps, the boosts and the trim
 Tell:=aDecoder.Tell;
 Spread:=PasLLMOpusCELTSpreadNormal;
 if (Tell+4)<=TotalBits then begin
  Spread:=aDecoder.DecodeICDF(PasLLMOpusCELTSpreadICDF,5);
 end;
 for Band:=0 to PasLLMOpusCELTCountBands-1 do begin
  Width:=(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band]) shl aLM;
  Allocation.Caps[Band]:=(((PasLLMOpusCELTCaps[aLM,CodedChannels,Band]+64)*CodedChannels)*Width) shr 2;
  Allocation.Offsets[Band]:=0;
 end;
 DynallocLogP:=6;
 TotalBits:=TotalBits shl PasLLMOpusCELTBitResolution;
 Tell:=aDecoder.TellFrac;
 for Band:=fStartBand to fEndBand-1 do begin
  Width:=(CodedChannels*(PasLLMOpusCELTBandEdges[Band+1]-PasLLMOpusCELTBandEdges[Band])) shl aLM;
  Quanta:=Min(Width shl PasLLMOpusCELTBitResolution,Max(6 shl PasLLMOpusCELTBitResolution,Width));
  LoopLogP:=DynallocLogP;
  Boost:=0;
  while ((Tell+(LoopLogP shl PasLLMOpusCELTBitResolution))<TotalBits) and (Boost<Allocation.Caps[Band]) do begin
   Flag:=aDecoder.DecodeBitLogP(LoopLogP);
   Tell:=aDecoder.TellFrac;
   if not Flag then begin
    break;
   end;
   inc(Boost,Quanta);
   dec(TotalBits,Quanta);
   LoopLogP:=1;
  end;
  Allocation.Offsets[Band]:=Boost;
  if Boost>0 then begin
   DynallocLogP:=Max(2,DynallocLogP-1);
  end;
 end;
 if (Tell+(6 shl PasLLMOpusCELTBitResolution))<=TotalBits then begin
  Allocation.Trim:=aDecoder.DecodeICDF(PasLLMOpusCELTTrimICDF,7);
 end else begin
  Allocation.Trim:=5;
 end;

 // The allocation
 Bits:=(((aLength*8) shl PasLLMOpusCELTBitResolution)-aDecoder.TellFrac)-1;
 if Transient and (aLM>=2) and (Bits>=((aLM+2) shl PasLLMOpusCELTBitResolution)) then begin
  AntiCollapseReserve:=1 shl PasLLMOpusCELTBitResolution;
 end else begin
  AntiCollapseReserve:=0;
 end;
 dec(Bits,AntiCollapseReserve);
 Allocation.StartBand:=fStartBand;
 Allocation.EndBand:=fEndBand;
 Allocation.Channels:=CodedChannels;
 Allocation.LM:=aLM;
 Allocation.Total:=Bits;
 Allocation.PreviousCodedBands:=0;
 Allocation.SignalBandwidth:=0;
 Allocation.Intensity:=0;
 Allocation.DualStereo:=false;
 PasLLMOpusCELTComputeAllocation(Allocation,nil,aDecoder);

 // The fine energy
 for Band:=fStartBand to fEndBand-1 do begin
  Fine:=Allocation.FineQuant[Band];
  if Fine<=0 then begin
   continue;
  end;
  for Channel:=0 to CodedChannels-1 do begin
   Value:=aDecoder.DecodeBits(Fine);
   Offset:=(((Value+0.5)*(1 shl (14-Fine)))*(1.0/16384.0))-0.5;
   Index:=Band+(Channel*PasLLMOpusCELTCountBands);
   fOldBandEnergies[Index]:=fOldBandEnergies[Index]+Offset;
  end;
 end;

 // The decode memory moved on by a frame
 for Channel:=0 to fChannels-1 do begin
  Memory:=fDecodeMemory[Channel];
  Move(Memory[aFrameSize],Memory[0],((PasLLMOpusCELTDecodeBufferSize-aFrameSize)+(PasLLMOpusCELTOverlap shr 1))*SizeOf(TPasLLMDouble));
 end;

 // The shapes, the anti-collapse flag, the final energy bits
 for Index:=0 to (2*PasLLMOpusCELTCountBands)-1 do begin
  CollapseMasks[Index]:=0;
 end;
 FillChar(fShapes[0],(CodedChannels*aFrameSize)*SizeOf(TPasLLMDouble),0);
 fSpread:=Spread;
 fSeed:=fRange;
 QuantizeAllBands(CodedChannels,@CollapseMasks[0],Allocation,Transient,TFResolutions,
                  ((aLength*8) shl PasLLMOpusCELTBitResolution)-AntiCollapseReserve,aLM);
 fRange:=fSeed;
 AntiCollapseOn:=false;
 if AntiCollapseReserve>0 then begin
  AntiCollapseOn:=aDecoder.DecodeBits(1)<>0;
 end;
 BitsLeft:=(aLength*8)-aDecoder.Tell;
 for Priority:=0 to 1 do begin
  Band:=fStartBand;
  while (Band<fEndBand) and (BitsLeft>=CodedChannels) do begin
   if (Allocation.FineQuant[Band]<PasLLMOpusCELTMaximumFineBits) and (Allocation.FinePriority[Band]=Priority) then begin
    for Channel:=0 to CodedChannels-1 do begin
     Value:=aDecoder.DecodeBits(1);
     Offset:=((Value-0.5)*(1 shl ((14-Allocation.FineQuant[Band])-1)))*(1.0/16384.0);
     Index:=Band+(Channel*PasLLMOpusCELTCountBands);
     fOldBandEnergies[Index]:=fOldBandEnergies[Index]+Offset;
     dec(BitsLeft);
    end;
   end;
   inc(Band);
  end;
 end;
 if AntiCollapseOn then begin
  AntiCollapse(CodedChannels,aFrameSize,aLM,@CollapseMasks[0],Allocation.Pulses,fRange);
 end;
 if Silence then begin
  for Index:=0 to (CodedChannels*PasLLMOpusCELTCountBands)-1 do begin
   fOldBandEnergies[Index]:=-28.0;
  end;
 end;

 // The synthesis and the post-filter
 Synthesis(CodedChannels,aFrameSize,EffectiveEnd,aLM,Transient,Silence);
 FrameMemory:=PasLLMOpusCELTDecodeBufferSize-aFrameSize;
 for Channel:=0 to fChannels-1 do begin
  fPostfilterPeriod:=Max(fPostfilterPeriod,PasLLMOpusCELTCombMinimumPeriod);
  fPostfilterPeriodOld:=Max(fPostfilterPeriodOld,PasLLMOpusCELTCombMinimumPeriod);
  CombFilter(@fDecodeMemory[Channel][FrameMemory],fPostfilterPeriodOld,fPostfilterPeriod,PasLLMOpusCELTShortBlockSize,
             fPostfilterGainOld,fPostfilterGain,fPostfilterTapsetOld,fPostfilterTapset);
  if aLM<>0 then begin
   CombFilter(@fDecodeMemory[Channel][FrameMemory+PasLLMOpusCELTShortBlockSize],fPostfilterPeriod,PostfilterPitch,
              aFrameSize-PasLLMOpusCELTShortBlockSize,fPostfilterGain,PostfilterGain,fPostfilterTapset,PostfilterTapset);
  end;
 end;
 fPostfilterPeriodOld:=fPostfilterPeriod;
 fPostfilterGainOld:=fPostfilterGain;
 fPostfilterTapsetOld:=fPostfilterTapset;
 fPostfilterPeriod:=PostfilterPitch;
 fPostfilterGain:=PostfilterGain;
 fPostfilterTapset:=PostfilterTapset;
 if aLM<>0 then begin
  fPostfilterPeriodOld:=fPostfilterPeriod;
  fPostfilterGainOld:=fPostfilterGain;
  fPostfilterTapsetOld:=fPostfilterTapset;
 end;

 // The energies kept for the frames after this one
 if CodedChannels=1 then begin
  for Band:=0 to PasLLMOpusCELTCountBands-1 do begin
   fOldBandEnergies[PasLLMOpusCELTCountBands+Band]:=fOldBandEnergies[Band];
  end;
 end;
 if Transient then begin
  for Index:=0 to (2*PasLLMOpusCELTCountBands)-1 do begin
   fOldLogEnergies[Index]:=Min(fOldLogEnergies[Index],fOldBandEnergies[Index]);
  end;
 end else begin
  fOldLogEnergies2:=fOldLogEnergies;
  fOldLogEnergies:=fOldBandEnergies;
 end;
 for Index:=0 to (2*PasLLMOpusCELTCountBands)-1 do begin
  fBackgroundLogEnergies[Index]:=Min(fBackgroundLogEnergies[Index]+(BlockCount*0.001),fOldBandEnergies[Index]);
 end;
 for Channel:=0 to 1 do begin
  for Band:=0 to PasLLMOpusCELTCountBands-1 do begin
   if (Band<fStartBand) or (Band>=fEndBand) then begin
    Index:=(Channel*PasLLMOpusCELTCountBands)+Band;
    fOldBandEnergies[Index]:=0.0;
    fOldLogEnergies[Index]:=-28.0;
    fOldLogEnergies2[Index]:=-28.0;
   end;
  end;
 end;
 fRange:=aDecoder.Range;
 fLossCount:=0;
 fDecoder:=nil;

end;

function TPasLLMOpusCELTDecoder.Decode(const aData:TPasLLMPointer;const aLength,aFrameSize:TPasLLMInt32;const aOutput:PPasLLMDouble;
                                       const aAccumulate:boolean;const aRangeDecoder:TPasLLMOpusRangeDecoder):boolean;
var LM:TPasLLMInt32;
begin
 case aFrameSize of
  120:begin
   LM:=0;
  end;
  240:begin
   LM:=1;
  end;
  480:begin
   LM:=2;
  end;
  960:begin
   LM:=3;
  end;
  else begin
   result:=false;
   exit;
  end;
 end;
 if (not assigned(aData)) or (aLength<=1) then begin
  DecodeLost(aFrameSize,LM);
 end else if aLength>1275 then begin
  result:=false;
  exit;
 end else if assigned(aRangeDecoder) then begin
  DecodeFrame(aRangeDecoder,aLength,aFrameSize,LM);
 end else begin
  fOwnRangeDecoder.Start(aData,aLength);
  DecodeFrame(fOwnRangeDecoder,aLength,aFrameSize,LM);
 end;
 Deemphasis(aFrameSize,aOutput,aAccumulate);
 result:=true;
end;

initialization
 InitializeCELTTables;
end.
