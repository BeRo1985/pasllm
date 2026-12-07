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
unit PasLLM.Audio.FLAC;
{$i PasLLM.inc}

// FLAC, the free lossless audio codec (RFC 9639), decoded from and encoded to memory.
//
// The decoder reads a native stream ("fLaC" and its metadata blocks; ID3v2 tags in front of it are passed over) or
// Ogg FLAC: a first packet of 7F "FLAC", the version of the mapping, the count of header packets, "fLaC" and the
// STREAMINFO block, then the other metadata blocks as packets of their own, then the frames. It takes 4 to 32 bits per
// sample and 1 to 8 channels, every channel assignment (left/side, side/right and mid/side, where the side channel of
// 32-bit audio needs 33 bits), constant, verbatim, fixed (order 0 to 4) and linear predictive subframes (order 1 to
// 32, summed in 64 bits), residuals in Rice partitions with 4- or 5-bit parameters and escaped partitions, wasted
// bits, and streams of fixed or variable block size. Each frame header must match its CRC-8 and each frame its CRC-16,
// the frames follow one another without a gap (frame numbers, or sample numbers for a variable block size, in order),
// and they keep the channel count and the bits of STREAMINFO. A rate missing from STREAMINFO is taken from the frames.
// Where STREAMINFO gives the count of samples the stream must hold exactly as many, and data behind them is ignored;
// where it gives the MD5 of the samples the decoded ones must match it. Anything malformed fails the whole stream,
// a stream cut off in its audio as well; only an ID3v1 tag at the end of a stream of unknown length is passed over.
// The samples come out as floats, integers scaled by 2^-(bits-1), or as the integers themselves.
//
// The encoder writes native FLAC from samples as integers of 4 to 32 bits, one to eight channels. The stream begins
// with "fLaC" and its blocks of metadata: STREAMINFO, a SEEKTABLE with a point every ten seconds of the frames
// announced, and a VORBIS_COMMENT with the vendor and the comments given. STREAMINFO is written once more by Finish,
// with the sizes of the frames, the count of the samples and the MD5 of the samples as given, and so is the seek
// table with the places of its frames.
//
// The samples are cut into blocks of a fixed size, each a frame of one subframe per channel. A subframe is the one of
// its kinds that takes the fewest bits: a constant, the samples verbatim, a fixed predictor of order 0 to 4, or a
// linear predictor of up to order 12 from the autocorrelation of the block in a Tukey window, through the recursion of
// Levinson and Durbin, its coefficients quantized with the error carried on. The residual is coded in Rice
// partitions, each with the parameter that suits it best. Low bits that are nought in every sample of a subframe are
// left out of it. Two channels are coded as left and right, left and side, side and right, or mid and side, whichever
// takes fewer bits. The samples are analysed as 64-bit integers, so that the side channel of 32-bit audio has its 33
// bits and the predictions of linear predictors are summed without overflow (bits, precision and order need at most
// 33+15+4 bits); a residual must fit a signed 32-bit integer without its lowest value, and a fixed or linear predictor
// whose residual does not is passed over for another one, the samples verbatim or a constant.
//
// The levels 0 to 8 trade time for size:
//
//   level  block  linear order  partitions  stereo      search
//     0    1152        -            3       left/right  -
//     1    1152        -            3       estimated   -
//     2    1152        -            3       all four    every fixed order
//     3    4096        6            4       estimated   -
//     4    4096        8            4       estimated   -
//     5    4096        8            5       estimated   -
//     6    4096        8            6       all four    -
//     7    4096       12            6       all four    every order
//     8    4096       12            6       all four    every order and four precisions
//
// Estimated: the order of the linear predictor from the error the recursion leaves, the stereo coding from the best
// fixed predictor of each of the four signals; otherwise each choice is coded and its bits counted.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio;

type EPasLLMFLAC=class(EPasLLMAudio);

     // The digest of MD5
     TPasLLMFLACMD5Digest=array[0..15] of TPasLLMUInt8;
     PPasLLMFLACMD5Digest=^TPasLLMFLACMD5Digest;

     // The four words of the state of MD5
     TPasLLMFLACMD5State=array[0..3] of TPasLLMUInt32;
     PPasLLMFLACMD5State=^TPasLLMFLACMD5State;

     // A block of 64 bytes as MD5 takes them
     TPasLLMFLACMD5Buffer=array[0..63] of TPasLLMUInt8;
     PPasLLMFLACMD5Buffer=^TPasLLMFLACMD5Buffer;

     // MD5 (RFC 1321), which STREAMINFO keeps of the samples: Start, Update with the bytes, Finish for the digest
     TPasLLMFLACMD5=record
      State:TPasLLMFLACMD5State;
      Buffer:TPasLLMFLACMD5Buffer;
      ByteCount:TPasLLMUInt64;
      procedure Start;
      procedure Update(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
      procedure Finish(out aDigest:TPasLLMFLACMD5Digest);
      procedure Transform(const aBlock:PPasLLMUInt8Array);
     end;
     PPasLLMFLACMD5=^TPasLLMFLACMD5;

     // The coefficients of a linear predictor
     TPasLLMFLACCoefficients=array[0..31] of TPasLLMInt32;
     PPasLLMFLACCoefficients=^TPasLLMFLACCoefficients;

     // The samples of one channel of a block as 64-bit integers, wide enough for the 33 bits of a side channel and for
     // the sums of the predictors
     TPasLLMFLACSamples=array of TPasLLMInt64;

     TPasLLMFLACSampleArray=array[0..65535] of TPasLLMInt64;
     PPasLLMFLACSampleArray=^TPasLLMFLACSampleArray;

     // The samples of every channel of a block
     TPasLLMFLACBlockSamples=array[0..7] of TPasLLMFLACSamples;
     PPasLLMFLACBlockSamples=^TPasLLMFLACBlockSamples;

     // Pointers to the samples of every channel of a block
     TPasLLMFLACSamplePointers=array[0..7] of PPasLLMFLACSampleArray;
     PPasLLMFLACSamplePointers=^TPasLLMFLACSamplePointers;

     // Frames by channel assignment: independent, left/side, side/right, mid/side
     TPasLLMFLACAssignmentCounts=array[0..3] of TPasLLMInt64;
     PPasLLMFLACAssignmentCounts=^TPasLLMFLACAssignmentCounts;

     // What the decoder met in a stream: the frames, whether their block size was variable and its range, the
     // subframes of each kind, the highest order of a linear predictor, the subframes with wasted bits and those of 33
     // bits, the residuals with 5-bit Rice parameters, the escaped partitions, and the frames of each channel
     // assignment
     TPasLLMFLACDecoderStatistics=record
      Frames:TPasLLMInt64;
      VariableBlockSize:boolean;
      MinimumBlockSize:TPasLLMInt32;
      MaximumBlockSize:TPasLLMInt32;
      ConstantSubframes:TPasLLMInt64;
      VerbatimSubframes:TPasLLMInt64;
      FixedSubframes:TPasLLMInt64;
      LPCSubframes:TPasLLMInt64;
      MaximumLPCOrder:TPasLLMInt32;
      WastedBitsSubframes:TPasLLMInt64;
      WideSubframes:TPasLLMInt64;
      Rice5BitResiduals:TPasLLMInt64;
      EscapedPartitions:TPasLLMInt64;
      Assignments:TPasLLMFLACAssignmentCounts;
     end;
     PPasLLMFLACDecoderStatistics=^TPasLLMFLACDecoderStatistics;

     { TPasLLMFLACDecoder }

     // Decodes a whole FLAC stream in memory, native or Ogg FLAC, into floats or integers stored channel by channel
     TPasLLMFLACDecoder=class
      private
       fData:PPasLLMUInt8Array;
       fSize:TPasLLMSizeInt;
       fBytePosition:TPasLLMSizeInt;
       fCache:TPasLLMUInt64;
       fCacheBits:TPasLLMInt32;
       fOggFrames:TPasLLMUInt8DynamicArray;
       fOgg:boolean;
       fStreamInfoSampleRate:TPasLLMInt32;
       fSampleRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fBitsPerSample:TPasLLMInt32;
       fTotalFrames:TPasLLMInt64;
       fMD5Expected:TPasLLMFLACMD5Digest;
       fHasMD5:boolean;
       fMD5:TPasLLMFLACMD5;
       fMD5Bytes:TPasLLMUInt8DynamicArray;
       fBlockingStrategy:TPasLLMInt32;
       fFrameNumber:TPasLLMInt64;
       fBlock:TPasLLMFLACBlockSamples;
       fBlockCapacity:TPasLLMInt32;
       fIntegers:boolean;
       fAudio:TPasLLMAudioSamples;
       fIntegerSamples:TPasLLMInt32DynamicArray;
       fCapacity:TPasLLMSizeInt;
       fFrames:TPasLLMSizeInt;
       fStatistics:TPasLLMFLACDecoderStatistics;
       procedure Fail;
       procedure Clear;
       procedure Refill;
       function ReadBits(const aCount:TPasLLMInt32):TPasLLMUInt32; {$ifdef CAN_INLINE}inline;{$endif}
       function ReadSigned(const aCount:TPasLLMInt32):TPasLLMInt64;
       function ReadUnary(const aLimit:TPasLLMUInt32):TPasLLMUInt32;
       function ReadCodedNumber(const aMaximumBytes:TPasLLMInt32):TPasLLMUInt64;
       function BytePosition:TPasLLMSizeInt;
       procedure ParseStreamInfo(const aBlock:PPasLLMUInt8Array);
       procedure DecodeNative(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt);
       procedure DecodeOgg(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt);
       procedure DecodeFrames(const aData:PPasLLMUInt8Array;const aStart,aSize:TPasLLMSizeInt);
       function DecodeFrame(const aPosition:TPasLLMSizeInt):TPasLLMSizeInt;
       procedure DecodeSubframe(const aSamples:PPasLLMFLACSampleArray;const aBits,aBlockSize:TPasLLMInt32);
       procedure DecodeResidual(const aSamples:PPasLLMFLACSampleArray;const aBlockSize,aOrder:TPasLLMInt32);
       procedure Reserve(const aFrames:TPasLLMInt64);
       procedure StoreBlock(const aBlockSize,aAssignment:TPasLLMInt32);
       procedure FinishOutput;
      public
       constructor Create;
       destructor Destroy; override;
       // Decodes the stream of aSize bytes at aData; aIntegers keeps the samples as integers in Integers instead of
       // floats in Audio. False for anything malformed, with nothing kept
       function Decode(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aIntegers:boolean=false):boolean;
      public
       property SampleRate:TPasLLMInt32 read fSampleRate;
       property Channels:TPasLLMInt32 read fChannels;
       property BitsPerSample:TPasLLMInt32 read fBitsPerSample;
       // The frames decoded, and those STREAMINFO announced (0 where it did not)
       property Frames:TPasLLMSizeInt read fFrames;
       property TotalFrames:TPasLLMInt64 read fTotalFrames;
       // Whether STREAMINFO held an MD5, which then matched
       property MD5Checked:boolean read fHasMD5;
       property Ogg:boolean read fOgg;
       property Audio:TPasLLMAudioSamples read fAudio;
       // The samples as integers, Frames of each channel one channel after the other
       property Integers:TPasLLMInt32DynamicArray read fIntegerSamples;
       property Statistics:TPasLLMFLACDecoderStatistics read fStatistics;
     end;

     TPasLLMFLACEncoderValues=array of TPasLLMDouble;

     TPasLLMFLACEncoderOffsets=array of TPasLLMInt64;

     TPasLLMFLACEncoderParameters=array[0..255] of TPasLLMInt32;
     PPasLLMFLACEncoderParameters=^TPasLLMFLACEncoderParameters;

     TPasLLMFLACEncoderSums=array[0..255] of TPasLLMUInt64;
     PPasLLMFLACEncoderSums=^TPasLLMFLACEncoderSums;

     TPasLLMFLACEncoderCounts=array[0..255] of TPasLLMInt64;
     PPasLLMFLACEncoderCounts=^TPasLLMFLACEncoderCounts;

     TPasLLMFLACEncoderPredictors=array[0..32,0..31] of TPasLLMDouble;
     PPasLLMFLACEncoderPredictors=^TPasLLMFLACEncoderPredictors;

     TPasLLMFLACEncoderErrors=array[0..32] of TPasLLMDouble;
     PPasLLMFLACEncoderErrors=^TPasLLMFLACEncoderErrors;

     TPasLLMFLACEncoderSignalSamples=array[0..7] of TPasLLMFLACSamples;
     PPasLLMFLACEncoderSignalSamples=^TPasLLMFLACEncoderSignalSamples;

     TPasLLMFLACEncoderChannelSignals=array[0..3] of TPasLLMFLACSamples;
     PPasLLMFLACEncoderChannelSignals=^TPasLLMFLACEncoderChannelSignals;

     TPasLLMFLACEncoderSubframeKind=
      (
       Constant,
       Verbatim,
       Fixed,
       LPC
      );
     PPasLLMFLACEncoderSubframeKind=^TPasLLMFLACEncoderSubframeKind;

     // A subframe as it is to be written: its kind, the low bits left out, the order of its predictor, the precision,
     // shift and coefficients of a linear one, and the Rice coding of its residual: the method (1 for parameters of
     // five bits), the order of the partitions and the parameter of each; its bits
     TPasLLMFLACEncoderSubframe=record
      Kind:TPasLLMFLACEncoderSubframeKind;
      Bits:TPasLLMInt32;
      Wasted:TPasLLMInt32;
      Order:TPasLLMInt32;
      Precision:TPasLLMInt32;
      Shift:TPasLLMInt32;
      Coefficients:TPasLLMFLACCoefficients;
      Method:TPasLLMInt32;
      PartitionOrder:TPasLLMInt32;
      Parameters:TPasLLMFLACEncoderParameters;
      Size:TPasLLMInt64;
     end;
     PPasLLMFLACEncoderSubframe=^TPasLLMFLACEncoderSubframe;

     TPasLLMFLACEncoderSubframes=array[0..7] of TPasLLMFLACEncoderSubframe;
     PPasLLMFLACEncoderSubframes=^TPasLLMFLACEncoderSubframes;

     TPasLLMFLACEncoderStereoSubframes=array[0..3] of TPasLLMFLACEncoderSubframe;
     PPasLLMFLACEncoderStereoSubframes=^TPasLLMFLACEncoderStereoSubframes;

     TPasLLMFLACEncoderResiduals=array[0..7] of TPasLLMInt32DynamicArray;
     PPasLLMFLACEncoderResiduals=^TPasLLMFLACEncoderResiduals;

     TPasLLMFLACEncoderStereoResiduals=array[0..3] of TPasLLMInt32DynamicArray;
     PPasLLMFLACEncoderStereoResiduals=^TPasLLMFLACEncoderStereoResiduals;

     { TPasLLMFLACEncoder }

     // A writer of native FLAC into a growing byte buffer
     TPasLLMFLACEncoder=class
      public
       const DefaultLevel=5;
             MinimumLevel=0;
             MaximumLevel=8;
             SeekPointSeconds=10;
      private
       fOutput:TPasLLMUInt8DynamicArray;
       fOutputSize:TPasLLMSizeInt;
       fFirstFramePosition:TPasLLMInt64;
       fSeekTablePosition:TPasLLMInt64;
       fCountSeekPoints:TPasLLMInt32;
       fSampleRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fBits:TPasLLMInt32;
       fLevel:TPasLLMInt32;
       fBlockSize:TPasLLMInt32;
       fMaximumLPCOrder:TPasLLMInt32;
       fMaximumPartitionOrder:TPasLLMInt32;
       fStereoSearch:TPasLLMInt32;
       fExhaustive:boolean;
       fPrecisionSearch:boolean;
       fAnnouncedFrames:TPasLLMInt64;
       fTotalFrames:TPasLLMInt64;
       fFrameNumber:TPasLLMInt64;
       fMinimumFrameSize:TPasLLMInt64;
       fMaximumFrameSize:TPasLLMInt64;
       fFrameOffsets:TPasLLMFLACEncoderOffsets;
       fFrameSampleCounts:TPasLLMFLACEncoderOffsets;
       fCountFrames:TPasLLMInt32;
       fMD5:TPasLLMFLACMD5;
       fMD5Bytes:TPasLLMUInt8DynamicArray;
       // The block being gathered, per channel, and how many of its samples are there
       fBlock:TPasLLMFLACEncoderSignalSamples;
       fBlockFill:TPasLLMInt32;
       // The signals of a stereo frame (left, right, side, mid), and the work of the subframes
       fSignals:TPasLLMFLACEncoderChannelSignals;
       fShifted:TPasLLMFLACSamples;
       fWorkResidual:TPasLLMInt32DynamicArray;
       fCandidateResidual:TPasLLMInt32DynamicArray;
       fResiduals:TPasLLMFLACEncoderResiduals;
       fStereoResiduals:TPasLLMFLACEncoderStereoResiduals;
       fSubframes:TPasLLMFLACEncoderSubframes;
       fStereoSubframes:TPasLLMFLACEncoderStereoSubframes;
       fWindowed:TPasLLMFLACEncoderValues;
       fWindow:TPasLLMFLACEncoderValues;
       fWindowSize:TPasLLMInt32;
       fZigZag:TPasLLMInt32DynamicArray;
       // The bytes of the frame being written, and the bits waiting for a whole byte
       fBytes:TPasLLMUInt8DynamicArray;
       fByteCount:TPasLLMInt32;
       fAccumulator:TPasLLMUInt64;
       fAccumulatorBits:TPasLLMInt32;
       fFinished:boolean;
       procedure Append(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
       procedure Patch(const aPosition:TPasLLMInt64;const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
       procedure PutByte(const aValue:TPasLLMUInt8);
       procedure PutBits(const aValue:TPasLLMUInt64;const aCount:TPasLLMInt32);
       procedure PutSigned(const aValue:TPasLLMInt64;const aCount:TPasLLMInt32);
       procedure PutUnary(const aZeros:TPasLLMUInt32);
       procedure PutCodedNumber(const aValue:TPasLLMUInt64);
       procedure AlignToByte;
       procedure WriteMetadataBlockHeader(const aLast:boolean;const aType:TPasLLMInt32;const aLength:TPasLLMInt32);
       procedure WriteStreamInfo;
       procedure WriteSeekTable;
       procedure WriteComments(const aComments:TPasLLMAudioTagComments);
       procedure UpdateWindow(const aCount:TPasLLMInt32);
       function RiceCost(const aResidual:TPasLLMInt32DynamicArray;const aCount,aOrder,aMaximumPartitionOrder:TPasLLMInt32;var aSubframe:TPasLLMFLACEncoderSubframe):TPasLLMInt64;
       function FixedResidual(const aSignal:TPasLLMFLACSamples;const aCount,aOrder:TPasLLMInt32;var aResidual:TPasLLMInt32DynamicArray):boolean;
       function LPCResidual(const aSignal:TPasLLMFLACSamples;const aCount,aOrder,aShift:TPasLLMInt32;const aCoefficients:TPasLLMFLACCoefficients;var aResidual:TPasLLMInt32DynamicArray):boolean;
       function Quantize(const aPredictor:array of TPasLLMDouble;const aOrder,aPrecision:TPasLLMInt32;out aCoefficients:TPasLLMFLACCoefficients;out aShift:TPasLLMInt32):boolean;
       function LinearPredictors(const aSignal:TPasLLMFLACSamples;const aCount,aMaximumOrder:TPasLLMInt32;out aPredictors:TPasLLMFLACEncoderPredictors;out aErrors:TPasLLMFLACEncoderErrors):boolean;
       function EstimateFixed(const aSignal:TPasLLMFLACSamples;const aCount:TPasLLMInt32):TPasLLMInt64;
       function AnalyzeSubframe(const aSignal:TPasLLMFLACSamples;const aCount,aBits:TPasLLMInt32;var aSubframe:TPasLLMFLACEncoderSubframe;var aResidual:TPasLLMInt32DynamicArray):TPasLLMInt64;
       procedure WriteSubframe(const aSignal:TPasLLMFLACSamples;const aCount:TPasLLMInt32;const aSubframe:TPasLLMFLACEncoderSubframe;const aResidual:TPasLLMInt32DynamicArray);
       procedure EncodeFrame(const aCount:TPasLLMInt32);
      public
       // A stream of aSampleRate, aChannels and aBits at aLevel; aAnnouncedFrames, the frames per channel to come as far
       // as they are known (nought where not), gives the seek table its points. aTags go into the block of comments
       constructor Create(const aSampleRate,aChannels,aBits:TPasLLMInt32;const aAnnouncedFrames:TPasLLMInt64;
                          const aLevel:TPasLLMInt32;const aTags:TPasLLMAudioTags); reintroduce;
       destructor Destroy; override;
       // aFrames frames of interleaved samples, each within aBits
       procedure Write(const aSamples:PPasLLMInt32;const aFrames:TPasLLMInt32);
       // The last block written, STREAMINFO and the seek table brought up to date
       procedure Finish;
       // The stream written so far, trimmed to its size
       function Output:TPasLLMUInt8DynamicArray;
       // The size of the block of a level
       class function BlockSizeOfLevel(const aLevel:TPasLLMInt32):TPasLLMInt32; static;
      public
       property TotalFrames:TPasLLMInt64 read fTotalFrames;
     end;

// Decodes native FLAC (an ID3v2 tag in front is skipped) or Ogg FLAC into floats; aBitsPerSample gets the bits of
// the stream. False for anything malformed.
function PasLLMDecodeFLAC(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;out aBitsPerSample:TPasLLMInt32):boolean;

// Encodes floats losslessly as native FLAC of aBitsPerSample (4 to 32) bits, each sample round(x*2^(bits-1)) clamped
// to the range of the bits, at aLevel (0 to 8), with aTags in its comments. False where the audio or the bits do not
// fit FLAC (1 to 8 channels, a rate of 1 to 1048575 Hz).
function PasLLMEncodeFLAC(const aAudio:TPasLLMAudioSamples;const aBitsPerSample:TPasLLMInt32;const aTags:TPasLLMAudioTags;out aData:TPasLLMUInt8DynamicArray;
                          const aLevel:TPasLLMInt32=TPasLLMFLACEncoder.DefaultLevel):boolean;

implementation

uses Math,
     PasLLM.Audio.Ogg;

// Types of metadata blocks.
const FLACMetadataStreamInfo=0;

      FLACMetadataPadding=1;

      FLACMetadataSeekTable=3;

      FLACMetadataVorbisComment=4;

      FLACMetadataInvalid=127;

      // Size of the STREAMINFO block
      FLACStreamInfoSize=34;

      // Size of the first packet of Ogg FLAC: signature, version, header count, "fLaC", block header, STREAMINFO
      FLACOggFirstPacketSize=51;

      // Channel assignments of a frame header
      FLACChannelIndependent=0;

      FLACChannelLeftSide=8;

      FLACChannelSideRight=9;

      FLACChannelMidSide=10;

      // The parameter of the Rice code that stands for an escape, for four and for five bits
      FLACRiceEscape4=15;

      FLACRiceEscape5=31;

      // Largest block size of a frame
      FLACMaximumBlockSize=65535;

      // Largest channel count of a stream
      FLACMaximumChannels=8;

      // The sample number of a seek point not in use
      FLACSeekPointPlaceholder=TPasLLMUInt64($ffffffffffffffff);

      // The vendor the encoder writes into its comments
      FLACVendor='PasLLM';

// The rates of the rate codes 1 to 11 of a frame header.
const FLACSampleRates:array[0..11] of TPasLLMInt32=(0,88200,176400,192000,8000,16000,22050,24000,32000,44100,48000,96000);

      // The bits of the sample size codes of a frame header, 0 for none
      FLACSampleSizes:array[0..7] of TPasLLMInt32=(0,8,12,0,16,20,24,32);

      // The left rotations of the 64 steps of MD5
      MD5Shifts:array[0..63] of TPasLLMUInt8=(7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
                                              5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
                                              4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
                                              6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21);

      // The additive constants of the 64 steps of MD5, the integer parts of abs(sin(i))*2^32
      MD5Constants:array[0..63] of TPasLLMUInt32=($d76aa478,$e8c7b756,$242070db,$c1bdceee,$f57c0faf,$4787c62a,$a8304613,$fd469501,
                                                  $698098d8,$8b44f7af,$ffff5bb1,$895cd7be,$6b901122,$fd987193,$a679438e,$49b40821,
                                                  $f61e2562,$c040b340,$265e5a51,$e9b6c7aa,$d62f105d,$02441453,$d8a1e681,$e7d3fbc8,
                                                  $21e1cde6,$c33707d6,$f4d50d87,$455a14ed,$a9e3e905,$fcefa3f8,$676f02d9,$8d2a4c8a,
                                                  $fffa3942,$8771f681,$6d9d6122,$fde5380c,$a4beea44,$4bdecfa9,$f6bb4b60,$bebfbc70,
                                                  $289b7ec6,$eaa127fa,$d4ef3085,$04881d05,$d9d4d039,$e6db99e5,$1fa27cf8,$c4ac5665,
                                                  $f4292244,$432aff97,$ab9423a7,$fc93a039,$655b59c3,$8f0ccc92,$ffeff47d,$85845dd1,
                                                  $6fa87e4f,$fe2ce6e0,$a3014314,$4e0811a1,$f7537e82,$bd3af235,$2ad7d2bb,$eb86d391);

      // Pi for the window of the encoder, and the floor of the variance its estimate of the order takes
      FLACPi:TPasLLMDouble=3.1415926535897932385;

      FLACMinimumVariance:TPasLLMDouble=1e-10;

// The tables of the check sums of a frame, filled once at initialization and unchanged afterwards.
type TPasLLMFLACCRC8Table=array[0..255] of TPasLLMUInt8;

     TPasLLMFLACCRC16Table=array[0..255] of TPasLLMUInt16;

var FLACCRC8Table:TPasLLMFLACCRC8Table;
    FLACCRC16Table:TPasLLMFLACCRC16Table;

// The tables of the check sums of a frame: CRC-8 with the polynomial x^8+x^2+x+1 over its header, CRC-16 with
// x^16+x^15+x^2+1 over all of it, both from nought.
procedure InitializeFLACCRCTables;
var Index,Bit:TPasLLMInt32;
    Value8:TPasLLMUInt8;
    Value16:TPasLLMUInt16;
begin
 for Index:=0 to 255 do begin
  Value8:=Index;
  for Bit:=0 to 7 do begin
   if (Value8 and $80)<>0 then begin
    Value8:=TPasLLMUInt8((Value8 shl 1) xor $07);
   end else begin
    Value8:=TPasLLMUInt8(Value8 shl 1);
   end;
  end;
  FLACCRC8Table[Index]:=Value8;
  Value16:=TPasLLMUInt16(Index shl 8);
  for Bit:=0 to 7 do begin
   if (Value16 and $8000)<>0 then begin
    Value16:=TPasLLMUInt16((Value16 shl 1) xor $8005);
   end else begin
    Value16:=TPasLLMUInt16(Value16 shl 1);
   end;
  end;
  FLACCRC16Table[Index]:=Value16;
 end;
end;

// The CRC-8 of a frame header over aSize bytes.
function FLACCRC8(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt):TPasLLMUInt32;
var Index:TPasLLMSizeInt;
    CRC:TPasLLMUInt8;
begin
 CRC:=0;
 for Index:=0 to aSize-1 do begin
  CRC:=FLACCRC8Table[CRC xor aData^[Index]];
 end;
 result:=CRC;
end;

// The CRC-16 of a frame over aSize bytes.
function FLACCRC16(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt):TPasLLMUInt32;
var Index:TPasLLMSizeInt;
    CRC:TPasLLMUInt16;
begin
 CRC:=0;
 for Index:=0 to aSize-1 do begin
  CRC:=TPasLLMUInt16((CRC shl 8) xor FLACCRC16Table[(CRC shr 8) xor aData^[Index]]);
 end;
 result:=CRC;
end;

// The count of zero bits above the highest set bit of a value that is not zero.
function FLACLeadingZeros64(const aValue:TPasLLMUInt64):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
{$ifdef fpc}
 result:=63-TPasLLMInt32(BsrQWord(aValue));
{$else}
 if (aValue shr 32)<>0 then begin
  result:=31-PasLLMAudioHighestBit(TPasLLMUInt32(aValue shr 32));
 end else begin
  result:=63-PasLLMAudioHighestBit(TPasLLMUInt32(aValue));
 end;
{$endif}
end;

// The exponent frexp gives: aValue=m*2^result with 0.5<=abs(m)<1; 0 for zero, an infinity or NaN.
function FLACFrexpExponent(const aValue:TPasLLMDouble):TPasLLMInt32;
var Bits,Fraction:TPasLLMUInt64;
    Exponent:TPasLLMInt32;
begin
 Move(aValue,Bits,SizeOf(TPasLLMUInt64));
 Exponent:=TPasLLMInt32((Bits shr 52) and $7ff);
 Fraction:=Bits and TPasLLMUInt64($000fffffffffffff);
 if (Exponent>0) and (Exponent<$7ff) then begin
  result:=Exponent-1022;
 end else if (Exponent=0) and (Fraction<>0) then begin
  result:=(63-FLACLeadingZeros64(Fraction))-1073;
 end else begin
  result:=0;
 end;
end;

// A residual folded onto the unsigned numbers: 0, -1, 1, -2, 2, ... as 0, 1, 2, 3, 4, ...
function FLACZigZag(const aValue:TPasLLMInt32):TPasLLMUInt32; {$ifdef CAN_INLINE}inline;{$endif}
begin
 if aValue>=0 then begin
  result:=TPasLLMUInt32(aValue) shl 1;
 end else begin
  result:=(TPasLLMUInt32(-(aValue+1)) shl 1) or 1;
 end;
end;

{ TPasLLMFLACMD5 }

procedure TPasLLMFLACMD5.Start;
begin
 State[0]:=TPasLLMUInt32($67452301);
 State[1]:=TPasLLMUInt32($efcdab89);
 State[2]:=TPasLLMUInt32($98badcfe);
 State[3]:=TPasLLMUInt32($10325476);
 ByteCount:=0;
 FillChar(Buffer,SizeOf(TPasLLMFLACMD5Buffer),#0);
end;

// The 64 steps over one block of 64 bytes.
procedure TPasLLMFLACMD5.Transform(const aBlock:PPasLLMUInt8Array);
var Words:array[0..15] of TPasLLMUInt32;
    ValueA,ValueB,ValueC,ValueD,Mixed:TPasLLMUInt32;
    Index,WordIndex:TPasLLMInt32;
begin

 // The block as little-endian words
 for Index:=0 to 15 do begin
  Words[Index]:=PasLLMAudioRead32LE(@aBlock^[Index*4]);
 end;

 // Four rounds of sixteen steps
 ValueA:=State[0];
 ValueB:=State[1];
 ValueC:=State[2];
 ValueD:=State[3];
 for Index:=0 to 63 do begin

  case Index shr 4 of
   0:begin
    Mixed:=(ValueB and ValueC) or ((not ValueB) and ValueD);
    WordIndex:=Index;
   end;
   1:begin
    Mixed:=(ValueD and ValueB) or ((not ValueD) and ValueC);
    WordIndex:=((5*Index)+1) and 15;
   end;
   2:begin
    Mixed:=(ValueB xor ValueC) xor ValueD;
    WordIndex:=((3*Index)+5) and 15;
   end;
   else begin
    Mixed:=ValueC xor (ValueB or (not ValueD));
    WordIndex:=(7*Index) and 15;
   end;
  end;

  Mixed:=((Mixed+ValueA)+MD5Constants[Index])+Words[WordIndex];
  ValueA:=ValueD;
  ValueD:=ValueC;
  ValueC:=ValueB;
  ValueB:=ValueB+((Mixed shl MD5Shifts[Index]) or (Mixed shr (32-MD5Shifts[Index])));

 end;
 State[0]:=State[0]+ValueA;
 State[1]:=State[1]+ValueB;
 State[2]:=State[2]+ValueC;
 State[3]:=State[3]+ValueD;

end;

procedure TPasLLMFLACMD5.Update(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
var Data:PPasLLMUInt8Array;
    Offset,Fill,Count:TPasLLMSizeInt;
begin

 if aSize<=0 then begin
  exit;
 end;
 Data:=aData;
 Fill:=TPasLLMSizeInt(ByteCount and 63);
 inc(ByteCount,TPasLLMUInt64(aSize));
 Offset:=0;

 // The block begun before, filled up
 if Fill>0 then begin
  Count:=64-Fill;
  if Count>aSize then begin
   Count:=aSize;
  end;
  Move(Data^[0],Buffer[Fill],Count);
  inc(Fill,Count);
  inc(Offset,Count);
  if Fill<64 then begin
   exit;
  end;
  Transform(@Buffer[0]);
 end;

 // Whole blocks straight from the data, the rest kept for later
 while (aSize-Offset)>=64 do begin
  Transform(@Data^[Offset]);
  inc(Offset,64);
 end;
 if Offset<aSize then begin
  Move(Data^[Offset],Buffer[0],aSize-Offset);
 end;

end;

procedure TPasLLMFLACMD5.Finish(out aDigest:TPasLLMFLACMD5Digest);
var Padding:array[0..71] of TPasLLMUInt8;
    BitCount:TPasLLMUInt64;
    Fill,PaddingSize,Index:TPasLLMInt32;
begin

 // A one bit, zeros up to 56 bytes into the block, the length in bits
 BitCount:=ByteCount shl 3;
 FillChar(Padding,SizeOf(Padding),#0);
 Padding[0]:=$80;
 Fill:=TPasLLMInt32(ByteCount and 63);
 if Fill<56 then begin
  PaddingSize:=56-Fill;
 end else begin
  PaddingSize:=120-Fill;
 end;
 PasLLMAudioWrite64LE(@Padding[PaddingSize],BitCount);
 Update(@Padding[0],PaddingSize+8);

 // The state as little-endian words
 for Index:=0 to 3 do begin
  PasLLMAudioWrite32LE(@aDigest[Index*4],State[Index]);
 end;

end;

{ TPasLLMFLACDecoder }

constructor TPasLLMFLACDecoder.Create;
var Index:TPasLLMInt32;
begin
 inherited Create;
 fOggFrames:=nil;
 fMD5Bytes:=nil;
 fIntegerSamples:=nil;
 fAudio.Samples:=nil;
 for Index:=0 to FLACMaximumChannels-1 do begin
  fBlock[Index]:=nil;
 end;
 Clear;
end;

destructor TPasLLMFLACDecoder.Destroy;
var Index:TPasLLMInt32;
begin
 fOggFrames:=nil;
 fMD5Bytes:=nil;
 fIntegerSamples:=nil;
 fAudio.Samples:=nil;
 for Index:=0 to FLACMaximumChannels-1 do begin
  fBlock[Index]:=nil;
 end;
 inherited Destroy;
end;

procedure TPasLLMFLACDecoder.Fail;
begin
 raise EPasLLMFLAC.Create('Malformed FLAC stream');
end;

// The state before a stream.
procedure TPasLLMFLACDecoder.Clear;
begin
 fData:=nil;
 fSize:=0;
 fBytePosition:=0;
 fCache:=0;
 fCacheBits:=0;
 fOggFrames:=nil;
 fOgg:=false;
 fStreamInfoSampleRate:=0;
 fSampleRate:=0;
 fChannels:=0;
 fBitsPerSample:=0;
 fTotalFrames:=0;
 FillChar(fMD5Expected,SizeOf(TPasLLMFLACMD5Digest),#0);
 fHasMD5:=false;
 fMD5.Start;
 fBlockingStrategy:=-1;
 fFrameNumber:=0;
 fBlockCapacity:=0;
 fIntegers:=false;
 fAudio.SampleRate:=0;
 fAudio.Channels:=0;
 fAudio.Frames:=0;
 fAudio.Samples:=nil;
 fIntegerSamples:=nil;
 fCapacity:=0;
 fFrames:=0;
 FillChar(fStatistics,SizeOf(TPasLLMFLACDecoderStatistics),#0);
end;

// The cache filled from the data byte by byte, its bits left-aligned and the unused ones below them zero.
procedure TPasLLMFLACDecoder.Refill;
begin
 while (fCacheBits<=56) and (fBytePosition<fSize) do begin
  fCache:=fCache or (TPasLLMUInt64(fData^[fBytePosition]) shl (56-fCacheBits));
  inc(fBytePosition);
  inc(fCacheBits,8);
 end;
end;

// aCount bits of 0 to 32, the highest first.
function TPasLLMFLACDecoder.ReadBits(const aCount:TPasLLMInt32):TPasLLMUInt32;
begin
 if aCount<=0 then begin
  result:=0;
 end else begin
  if fCacheBits<aCount then begin
   Refill;
   if fCacheBits<aCount then begin
    Fail;
   end;
  end;
  result:=TPasLLMUInt32(fCache shr (64-aCount));
  fCache:=fCache shl aCount;
  dec(fCacheBits,aCount);
 end;
end;

// A two's complement number of aCount bits, 0 to 64.
function TPasLLMFLACDecoder.ReadSigned(const aCount:TPasLLMInt32):TPasLLMInt64;
var Value:TPasLLMUInt64;
begin
 if aCount<=0 then begin
  result:=0;
 end else begin
  if aCount<=32 then begin
   Value:=ReadBits(aCount);
  end else begin
   Value:=TPasLLMUInt64(ReadBits(aCount-32)) shl 32;
   Value:=Value or ReadBits(32);
  end;
  result:=PasLLMAudioShiftRight64(TPasLLMInt64(Value shl (64-aCount)),64-aCount);
 end;
end;

// The count of zero bits before the next one bit, which is passed over; more than aLimit is malformed.
function TPasLLMFLACDecoder.ReadUnary(const aLimit:TPasLLMUInt32):TPasLLMUInt32;
var Count:TPasLLMUInt64;
    Zeros:TPasLLMInt32;
begin

 // Cached bits that are all zero, counted and replaced
 Count:=0;
 while fCache=0 do begin
  inc(Count,TPasLLMUInt64(fCacheBits));
  fCacheBits:=0;
  if Count>aLimit then begin
   Fail;
  end;
  Refill;
  if fCacheBits=0 then begin
   Fail;
  end;
 end;

 // The zeros above the one bit, then the one bit
 Zeros:=FLACLeadingZeros64(fCache);
 inc(Count,TPasLLMUInt64(Zeros));
 if Count>aLimit then begin
  Fail;
 end;
 if Zeros<63 then begin
  fCache:=fCache shl (Zeros+1);
 end else begin
  fCache:=0;
 end;
 dec(fCacheBits,Zeros+1);
 result:=TPasLLMUInt32(Count);

end;

// A number in the coding of UTF-8, extended to seven bytes and 36 bits, of at most aMaximumBytes bytes.
function TPasLLMFLACDecoder.ReadCodedNumber(const aMaximumBytes:TPasLLMInt32):TPasLLMUInt64;
var First,Continuation:TPasLLMUInt32;
    Count,Index:TPasLLMInt32;
begin
 First:=ReadBits(8);
 if (First and $80)=0 then begin
  result:=First;
 end else begin

  // The leading ones of the first byte tell the count of the bytes that follow
  if (First and $e0)=$c0 then begin
   Count:=1;
   result:=First and $1f;
  end else if (First and $f0)=$e0 then begin
   Count:=2;
   result:=First and $0f;
  end else if (First and $f8)=$f0 then begin
   Count:=3;
   result:=First and $07;
  end else if (First and $fc)=$f8 then begin
   Count:=4;
   result:=First and $03;
  end else if (First and $fe)=$fc then begin
   Count:=5;
   result:=First and $01;
  end else if First=$fe then begin
   Count:=6;
   result:=0;
  end else begin
   Count:=0;
   result:=0;
   Fail;
  end;
  if (Count+1)>aMaximumBytes then begin
   Fail;
  end;

  // Six bits from each following byte, which must be a continuation
  for Index:=1 to Count do begin
   Continuation:=ReadBits(8);
   if (Continuation and $c0)<>$80 then begin
    Fail;
   end;
   result:=(result shl 6) or (Continuation and $3f);
  end;

 end;
end;

// The position of the next unread byte, where the reader stands on a byte boundary.
function TPasLLMFLACDecoder.BytePosition:TPasLLMSizeInt;
begin
 result:=fBytePosition-(fCacheBits shr 3);
end;

// The STREAMINFO block: rate, channels, bits, the count of samples and their MD5; the sizes of blocks and frames are
// not needed.
procedure TPasLLMFLACDecoder.ParseStreamInfo(const aBlock:PPasLLMUInt8Array);
var Value:TPasLLMUInt64;
    Index:TPasLLMInt32;
begin
 Value:=PasLLMAudioRead64BE(@aBlock^[10]);
 fStreamInfoSampleRate:=TPasLLMInt32(Value shr 44);
 fChannels:=TPasLLMInt32((Value shr 41) and 7)+1;
 fBitsPerSample:=TPasLLMInt32((Value shr 36) and 31)+1;
 fTotalFrames:=TPasLLMInt64(Value and TPasLLMUInt64($fffffffff));
 if fBitsPerSample<4 then begin
  Fail;
 end;
 fSampleRate:=fStreamInfoSampleRate;
 Move(aBlock^[18],fMD5Expected[0],SizeOf(TPasLLMFLACMD5Digest));
 fHasMD5:=false;
 for Index:=0 to 15 do begin
  if fMD5Expected[Index]<>0 then begin
   fHasMD5:=true;
  end;
 end;
end;

// A native stream: ID3v2 tags, "fLaC", the metadata blocks with STREAMINFO first, then the frames.
procedure TPasLLMFLACDecoder.DecodeNative(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt);
var Position,TagSize,BlockLength:TPasLLMSizeInt;
    Header,BlockType:TPasLLMInt32;
    First,Last:boolean;
begin

 // ID3v2 tags in front, each with a header of ten bytes, a size of four times seven bits and maybe a footer
 Position:=0;
 while ((aSize-Position)>=10) and (aData^[Position]=ord('I')) and (aData^[Position+1]=ord('D')) and (aData^[Position+2]=ord('3')) do begin
  if (aData^[Position+3]=$ff) or (aData^[Position+4]=$ff) or
     (((((aData^[Position+6] or aData^[Position+7]) or aData^[Position+8]) or aData^[Position+9]) and $80)<>0) then begin
   Fail;
  end;
  TagSize:=(((TPasLLMSizeInt(aData^[Position+6]) shl 21) or
             (TPasLLMSizeInt(aData^[Position+7]) shl 14)) or
            (TPasLLMSizeInt(aData^[Position+8]) shl 7)) or
           TPasLLMSizeInt(aData^[Position+9]);
  if (aData^[Position+5] and $10)<>0 then begin
   inc(TagSize,10);
  end;
  if TagSize>((aSize-Position)-10) then begin
   Fail;
  end;
  inc(Position,10+TagSize);
 end;

 // The marker
 if ((aSize-Position)<4) or (aData^[Position]<>ord('f')) or (aData^[Position+1]<>ord('L')) or
    (aData^[Position+2]<>ord('a')) or (aData^[Position+3]<>ord('C')) then begin
  Fail;
 end;
 inc(Position,4);

 // The metadata blocks, STREAMINFO first and only there, up to the one marked as the last
 First:=true;
 repeat
  if (aSize-Position)<4 then begin
   Fail;
  end;
  Header:=aData^[Position];
  Last:=(Header and $80)<>0;
  BlockType:=Header and $7f;
  BlockLength:=((TPasLLMSizeInt(aData^[Position+1]) shl 16) or (TPasLLMSizeInt(aData^[Position+2]) shl 8)) or TPasLLMSizeInt(aData^[Position+3]);
  inc(Position,4);
  if BlockLength>(aSize-Position) then begin
   Fail;
  end;
  if First then begin
   if (BlockType<>FLACMetadataStreamInfo) or (BlockLength<FLACStreamInfoSize) then begin
    Fail;
   end;
   ParseStreamInfo(@aData^[Position]);
   First:=false;
  end else if (BlockType=FLACMetadataStreamInfo) or (BlockType=FLACMetadataInvalid) then begin
   Fail;
  end;
  inc(Position,BlockLength);
 until Last;

 DecodeFrames(aData,Position,aSize);

end;

// Ogg FLAC: the first packet with STREAMINFO, the metadata packets passed over, the frames of the packets after them
// put together.
procedure TPasLLMFLACDecoder.DecodeOgg(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt);
var Reader:TPasLLMOggReader;
    Packet:PPasLLMUInt8Array;
    PacketSize,FramesSize:TPasLLMSizeInt;
    Index:TPasLLMInt32;
    AudioBegun:boolean;
begin
 fOgg:=true;
 Reader:=TPasLLMOggReader.Create(aData,aSize,PasLLMOggCodecSignature(TPasLLMOggCodec.FLAC),false);
 try

  // The first packet: signature, mapping version 1, header count, "fLaC", the header of STREAMINFO and its body
  if (not Reader.Found) or (Reader.CountPackets<1) then begin
   Fail;
  end;
  Packet:=Reader.PacketData(0);
  PacketSize:=Reader.Packets[0].Size;
  if (PacketSize<FLACOggFirstPacketSize) or (Packet^[5]<>1) or (Packet^[9]<>ord('f')) or (Packet^[10]<>ord('L')) or
     (Packet^[11]<>ord('a')) or (Packet^[12]<>ord('C')) or ((Packet^[13] and $7f)<>FLACMetadataStreamInfo) or
     ((((TPasLLMInt32(Packet^[14]) shl 16) or (TPasLLMInt32(Packet^[15]) shl 8)) or TPasLLMInt32(Packet^[16]))<FLACStreamInfoSize) then begin
   Fail;
  end;
  ParseStreamInfo(@Packet^[17]);

  // The packets of metadata blocks, which never begin with 255, up to the first frame; the frames after it
  fOggFrames:=nil;
  FramesSize:=0;
  for Index:=1 to Reader.CountPackets-1 do begin
   PacketSize:=Reader.Packets[Index].Size;
   if PacketSize>0 then begin
    FramesSize:=FramesSize+PacketSize;
   end;
  end;
  SetLength(fOggFrames,FramesSize);
  FramesSize:=0;
  AudioBegun:=false;
  for Index:=1 to Reader.CountPackets-1 do begin
   Packet:=Reader.PacketData(Index);
   PacketSize:=Reader.Packets[Index].Size;
   if PacketSize<=0 then begin
    continue;
   end;
   if (not AudioBegun) and (Packet^[0]<>$ff) then begin
    continue;
   end;
   AudioBegun:=true;
   Move(Packet^[0],fOggFrames[FramesSize],PacketSize);
   inc(FramesSize,PacketSize);
  end;

 finally
  FreeAndNil(Reader);
 end;

 if FramesSize>0 then begin
  DecodeFrames(@fOggFrames[0],0,FramesSize);
 end else begin
  DecodeFrames(nil,0,0);
 end;
end;

// The frames from aStart up to aSize, one after the other.
procedure TPasLLMFLACDecoder.DecodeFrames(const aData:PPasLLMUInt8Array;const aStart,aSize:TPasLLMSizeInt);
var Position:TPasLLMSizeInt;
    Initial,Plausible:TPasLLMInt64;
begin

 fData:=aData;
 fSize:=aSize;

 // Room for the samples: as announced where the data could plausibly hold them, otherwise growing with the frames
 if fTotalFrames>0 then begin
  Plausible:=((TPasLLMInt64(aSize-aStart)*4)+1048576) div fChannels;
  if fTotalFrames<Plausible then begin
   Initial:=fTotalFrames;
  end else begin
   Initial:=Plausible;
  end;
 end else begin
  Initial:=(TPasLLMInt64(aSize-aStart) div fChannels)+4096;
 end;
 Reserve(Initial);

 // The frames up to the end of the data, the count of samples announced, or an ID3v1 tag at the end
 Position:=aStart;
 while Position<fSize do begin
  if (fTotalFrames>0) and (fFrames>=fTotalFrames) then begin
   break;
  end;
  if ((fSize-Position)=128) and (fData^[Position]=ord('T')) and (fData^[Position+1]=ord('A')) and (fData^[Position+2]=ord('G')) then begin
   break;
  end;
  Position:=DecodeFrame(Position);
 end;

 FinishOutput;

end;

// The frame at aPosition, checked and stored; the position behind it.
function TPasLLMFLACDecoder.DecodeFrame(const aPosition:TPasLLMSizeInt):TPasLLMSizeInt;
var Strategy,BlockSizeCode,RateCode,Assignment,SizeCode,BlockSize,SampleRate,Bits,Channels,Channel,ChannelBits:TPasLLMInt32;
    HeaderEnd,FrameEnd:TPasLLMSizeInt;
    Number:TPasLLMUInt64;
    StoredCRC:TPasLLMUInt32;
begin

 // The reader at the start of the frame
 fBytePosition:=aPosition;
 fCache:=0;
 fCacheBits:=0;

 // The sync code, the blocking strategy, which stays the same in a stream, and the codes of the block size, the rate,
 // the channels and the bits, then a reserved zero bit
 if ReadBits(15)<>$7ffc then begin
  Fail;
 end;
 Strategy:=ReadBits(1);
 if fBlockingStrategy<0 then begin
  fBlockingStrategy:=Strategy;
  fStatistics.VariableBlockSize:=Strategy<>0;
 end else if Strategy<>fBlockingStrategy then begin
  Fail;
 end;
 BlockSizeCode:=ReadBits(4);
 RateCode:=ReadBits(4);
 Assignment:=ReadBits(4);
 SizeCode:=ReadBits(3);
 if ReadBits(1)<>0 then begin
  Fail;
 end;

 // The number of the frame, or of its first sample with a variable block size, in order
 if Strategy=0 then begin
  Number:=ReadCodedNumber(6);
  if Number<>TPasLLMUInt64(fFrameNumber) then begin
   Fail;
  end;
 end else begin
  Number:=ReadCodedNumber(7);
  if Number<>TPasLLMUInt64(fFrames) then begin
   Fail;
  end;
 end;

 // The block size, from its code or from the bits after the number
 case BlockSizeCode of
  1:begin
   BlockSize:=192;
  end;
  2..5:begin
   BlockSize:=576 shl (BlockSizeCode-2);
  end;
  6:begin
   BlockSize:=TPasLLMInt32(ReadBits(8))+1;
  end;
  7:begin
   BlockSize:=TPasLLMInt32(ReadBits(16))+1;
  end;
  8..15:begin
   BlockSize:=256 shl (BlockSizeCode-8);
  end;
  else begin
   BlockSize:=0;
   Fail;
  end;
 end;
 if BlockSize>FLACMaximumBlockSize then begin
  Fail;
 end;

 // The rate, from its code, from the bits after the block size or from STREAMINFO; the same in every frame
 case RateCode of
  0:begin
   SampleRate:=fStreamInfoSampleRate;
  end;
  1..11:begin
   SampleRate:=FLACSampleRates[RateCode];
  end;
  12:begin
   SampleRate:=TPasLLMInt32(ReadBits(8))*1000;
  end;
  13:begin
   SampleRate:=TPasLLMInt32(ReadBits(16));
  end;
  14:begin
   SampleRate:=TPasLLMInt32(ReadBits(16))*10;
  end;
  else begin
   SampleRate:=0;
   Fail;
  end;
 end;
 if SampleRate<=0 then begin
  Fail;
 end;
 if fSampleRate=0 then begin
  fSampleRate:=SampleRate;
 end else if SampleRate<>fSampleRate then begin
  Fail;
 end;

 // Channels and bits as in STREAMINFO
 if Assignment<8 then begin
  Channels:=Assignment+1;
 end else if Assignment<=FLACChannelMidSide then begin
  Channels:=2;
 end else begin
  Channels:=0;
  Fail;
 end;
 if Channels<>fChannels then begin
  Fail;
 end;
 if SizeCode=0 then begin
  Bits:=fBitsPerSample;
 end else begin
  Bits:=FLACSampleSizes[SizeCode];
 end;
 if Bits<>fBitsPerSample then begin
  Fail;
 end;

 // The check sum of the header
 HeaderEnd:=BytePosition;
 StoredCRC:=ReadBits(8);
 if StoredCRC<>FLACCRC8(@fData^[aPosition],HeaderEnd-aPosition) then begin
  Fail;
 end;

 // The subframes, a side channel with one bit more
 if BlockSize>fBlockCapacity then begin
  for Channel:=0 to fChannels-1 do begin
   SetLength(fBlock[Channel],BlockSize);
  end;
  fBlockCapacity:=BlockSize;
 end;
 for Channel:=0 to Channels-1 do begin
  ChannelBits:=Bits;
  if ((Assignment=FLACChannelLeftSide) and (Channel=1)) or
     ((Assignment=FLACChannelSideRight) and (Channel=0)) or
     ((Assignment=FLACChannelMidSide) and (Channel=1)) then begin
   inc(ChannelBits);
  end;
  DecodeSubframe(@fBlock[Channel][0],ChannelBits,BlockSize);
 end;

 // Zero bits up to the byte boundary, then the check sum of the frame
 if (fCacheBits and 7)<>0 then begin
  if ReadBits(fCacheBits and 7)<>0 then begin
   Fail;
  end;
 end;
 FrameEnd:=BytePosition;
 StoredCRC:=ReadBits(16);
 if StoredCRC<>FLACCRC16(@fData^[aPosition],FrameEnd-aPosition) then begin
  Fail;
 end;
 result:=BytePosition;

 // The samples out
 StoreBlock(BlockSize,Assignment);
 inc(fFrameNumber);
 inc(fStatistics.Frames);
 if Assignment<8 then begin
  inc(fStatistics.Assignments[0]);
 end else begin
  inc(fStatistics.Assignments[Assignment-7]);
 end;
 if (fStatistics.MinimumBlockSize=0) or (BlockSize<fStatistics.MinimumBlockSize) then begin
  fStatistics.MinimumBlockSize:=BlockSize;
 end;
 if BlockSize>fStatistics.MaximumBlockSize then begin
  fStatistics.MaximumBlockSize:=BlockSize;
 end;

end;

// A subframe of aBits into aSamples: its kind, its wasted bits, its samples.
procedure TPasLLMFLACDecoder.DecodeSubframe(const aSamples:PPasLLMFLACSampleArray;const aBits,aBlockSize:TPasLLMInt32);
var Kind,Wasted,Bits,Order,Precision,Shift,Index,CoefficientIndex:TPasLLMInt32;
    Value,Sum:TPasLLMInt64;
    Coefficients:TPasLLMFLACCoefficients;
begin

 // A zero bit, the kind, and the count of low bits left out
 if ReadBits(1)<>0 then begin
  Fail;
 end;
 Kind:=ReadBits(6);
 Wasted:=0;
 if ReadBits(1)<>0 then begin
  Wasted:=TPasLLMInt32(ReadUnary(aBits))+1;
  inc(fStatistics.WastedBitsSubframes);
 end;
 Bits:=aBits-Wasted;
 if Bits<1 then begin
  Fail;
 end;
 if aBits>32 then begin
  inc(fStatistics.WideSubframes);
 end;

 case Kind of

  0:begin

   // One value for the whole block
   Value:=ReadSigned(Bits);
   for Index:=0 to aBlockSize-1 do begin
    aSamples^[Index]:=Value;
   end;
   inc(fStatistics.ConstantSubframes);

  end;

  1:begin

   // The samples as they are
   for Index:=0 to aBlockSize-1 do begin
    aSamples^[Index]:=ReadSigned(Bits);
   end;
   inc(fStatistics.VerbatimSubframes);

  end;

  8..12:begin

   // A fixed predictor: the warm-up samples, the residual, the samples from both
   Order:=Kind-8;
   if Order>aBlockSize then begin
    Fail;
   end;
   for Index:=0 to Order-1 do begin
    aSamples^[Index]:=ReadSigned(Bits);
   end;
   DecodeResidual(aSamples,aBlockSize,Order);
   case Order of
    1:begin
     for Index:=1 to aBlockSize-1 do begin
      aSamples^[Index]:=aSamples^[Index]+aSamples^[Index-1];
     end;
    end;
    2:begin
     for Index:=2 to aBlockSize-1 do begin
      aSamples^[Index]:=(aSamples^[Index]+(2*aSamples^[Index-1]))-aSamples^[Index-2];
     end;
    end;
    3:begin
     for Index:=3 to aBlockSize-1 do begin
      aSamples^[Index]:=((aSamples^[Index]+(3*aSamples^[Index-1]))-(3*aSamples^[Index-2]))+aSamples^[Index-3];
     end;
    end;
    4:begin
     for Index:=4 to aBlockSize-1 do begin
      aSamples^[Index]:=(((aSamples^[Index]+(4*aSamples^[Index-1]))-(6*aSamples^[Index-2]))+(4*aSamples^[Index-3]))-aSamples^[Index-4];
     end;
    end;
    else begin
    end;
   end;
   inc(fStatistics.FixedSubframes);

  end;

  32..63:begin

   // A linear predictor: the warm-up samples, the precision of the coefficients, the shift, which may not be
   // negative, the coefficients and the residual
   Order:=(Kind and 31)+1;
   if Order>aBlockSize then begin
    Fail;
   end;
   for Index:=0 to Order-1 do begin
    aSamples^[Index]:=ReadSigned(Bits);
   end;
   FillChar(Coefficients,SizeOf(TPasLLMFLACCoefficients),#0);
   Precision:=ReadBits(4);
   if Precision=15 then begin
    Fail;
   end;
   inc(Precision);
   Shift:=TPasLLMInt32(ReadSigned(5));
   if Shift<0 then begin
    Fail;
   end;
   for CoefficientIndex:=0 to Order-1 do begin
    Coefficients[CoefficientIndex]:=TPasLLMInt32(ReadSigned(Precision));
   end;
   DecodeResidual(aSamples,aBlockSize,Order);

   // Each sample the residual plus the prediction from the samples before it, summed in 64 bits
   for Index:=Order to aBlockSize-1 do begin
    Sum:=0;
    for CoefficientIndex:=0 to Order-1 do begin
     inc(Sum,TPasLLMInt64(Coefficients[CoefficientIndex])*aSamples^[(Index-1)-CoefficientIndex]);
    end;
    aSamples^[Index]:=aSamples^[Index]+PasLLMAudioShiftRight64(Sum,Shift);
   end;
   inc(fStatistics.LPCSubframes);
   if Order>fStatistics.MaximumLPCOrder then begin
    fStatistics.MaximumLPCOrder:=Order;
   end;

  end;

  else begin
   Fail;
  end;

 end;

 // The low bits left out back in
 if Wasted>0 then begin
  for Index:=0 to aBlockSize-1 do begin
   aSamples^[Index]:=aSamples^[Index] shl Wasted;
  end;
 end;

end;

// The residual of a predictor of aOrder into aSamples behind its warm-up samples: the coding method, the order of the
// partitions, then each partition with its Rice parameter or an escape to plain numbers of a given width.
procedure TPasLLMFLACDecoder.DecodeResidual(const aSamples:PPasLLMFLACSampleArray;const aBlockSize,aOrder:TPasLLMInt32);
var Method,ParameterBits,Escape,PartitionOrder,Partitions,Partition,Parameter,EscapeBits,Count,Position,Index:TPasLLMInt32;
    Quotient,Folded,Limit:TPasLLMUInt32;
begin

 // The method: Rice parameters of four or of five bits
 Method:=ReadBits(2);
 case Method of
  0:begin
   ParameterBits:=4;
   Escape:=FLACRiceEscape4;
  end;
  1:begin
   ParameterBits:=5;
   Escape:=FLACRiceEscape5;
   inc(fStatistics.Rice5BitResiduals);
  end;
  else begin
   ParameterBits:=0;
   Escape:=0;
   Fail;
  end;
 end;

 // The partitions divide the block evenly, and each is longer than the predictor order, as the first holds the
 // warm-up samples
 PartitionOrder:=ReadBits(4);
 Partitions:=1 shl PartitionOrder;
 if ((aBlockSize and (Partitions-1))<>0) or ((aBlockSize shr PartitionOrder)<=aOrder) then begin
  Fail;
 end;

 Position:=aOrder;
 for Partition:=0 to Partitions-1 do begin

  Count:=aBlockSize shr PartitionOrder;
  if Partition=0 then begin
   dec(Count,aOrder);
  end;
  Parameter:=ReadBits(ParameterBits);

  if Parameter=Escape then begin

   // Plain two's complement numbers of the width given, all zero for no bits
   EscapeBits:=ReadBits(5);
   for Index:=Position to (Position+Count)-1 do begin
    aSamples^[Index]:=ReadSigned(EscapeBits);
   end;
   inc(fStatistics.EscapedPartitions);

  end else begin

   // Rice codes: the quotient in unary, the remainder in the parameter's bits, the sign in the lowest bit; the
   // folded value within 32 bits
   Limit:=TPasLLMUInt32($ffffffff) shr Parameter;
   for Index:=Position to (Position+Count)-1 do begin
    Quotient:=ReadUnary(Limit);
    Folded:=(Quotient shl Parameter) or ReadBits(Parameter);
    if (Folded and 1)<>0 then begin
     aSamples^[Index]:=(-TPasLLMInt64(Folded shr 1))-1;
    end else begin
     aSamples^[Index]:=TPasLLMInt64(Folded shr 1);
    end;
   end;

  end;

  inc(Position,Count);

 end;

end;

// Room for aFrames frames of every channel; the channels move apart as it grows.
procedure TPasLLMFLACDecoder.Reserve(const aFrames:TPasLLMInt64);
var NewCapacity:TPasLLMInt64;
    Channel:TPasLLMInt32;
    NewFloats:TPasLLMFloatDynamicArray;
    NewIntegers:TPasLLMInt32DynamicArray;
begin

 if aFrames<=fCapacity then begin
  exit;
 end;

 // Twice the room so far at least, but not beyond the count announced
 NewCapacity:=TPasLLMInt64(fCapacity)*2;
 if NewCapacity<aFrames then begin
  NewCapacity:=aFrames;
 end;
 if (fTotalFrames>0) and (aFrames<=fTotalFrames) and (NewCapacity>fTotalFrames) then begin
  NewCapacity:=fTotalFrames;
 end;
 if NewCapacity>(high(TPasLLMSizeInt) div (fChannels*SizeOf(TPasLLMFloat))) then begin
  Fail;
 end;

 // The samples so far into the new room, channel by channel
 if fIntegers then begin
  NewIntegers:=nil;
  SetLength(NewIntegers,TPasLLMSizeInt(NewCapacity)*fChannels);
  if fFrames>0 then begin
   for Channel:=0 to fChannels-1 do begin
    Move(fIntegerSamples[Channel*fCapacity],NewIntegers[Channel*TPasLLMSizeInt(NewCapacity)],fFrames*SizeOf(TPasLLMInt32));
   end;
  end;
  fIntegerSamples:=NewIntegers;
 end else begin
  NewFloats:=nil;
  SetLength(NewFloats,TPasLLMSizeInt(NewCapacity)*fChannels);
  if fFrames>0 then begin
   for Channel:=0 to fChannels-1 do begin
    Move(fAudio.Samples[Channel*fCapacity],NewFloats[Channel*TPasLLMSizeInt(NewCapacity)],fFrames*SizeOf(TPasLLMFloat));
   end;
  end;
  fAudio.Samples:=NewFloats;
 end;
 fCapacity:=TPasLLMSizeInt(NewCapacity);

end;

// The block of the frame decorrelated, checked against the bits of the stream, stored and added to the MD5.
procedure TPasLLMFLACDecoder.StoreBlock(const aBlockSize,aAssignment:TPasLLMInt32);
var Index,Channel,BytesPerSample:TPasLLMInt32;
    Mid,Side,Value,Minimum,Maximum:TPasLLMInt64;
    Left,Right,Samples:PPasLLMFLACSampleArray;
    Floats:PPasLLMFloatArray;
    Integers:PPasLLMInt32Array;
    Scale:TPasLLMDouble;
    Bytes:PPasLLMUInt8Array;
    ByteIndex:TPasLLMSizeInt;
    Pointers:TPasLLMFLACSamplePointers;
begin

 // Left and right from the stereo coding
 if aAssignment>=FLACChannelLeftSide then begin
  Left:=@fBlock[0][0];
  Right:=@fBlock[1][0];
  case aAssignment of
   FLACChannelLeftSide:begin
    for Index:=0 to aBlockSize-1 do begin
     Right^[Index]:=Left^[Index]-Right^[Index];
    end;
   end;
   FLACChannelSideRight:begin
    for Index:=0 to aBlockSize-1 do begin
     Left^[Index]:=Left^[Index]+Right^[Index];
    end;
   end;
   FLACChannelMidSide:begin
    for Index:=0 to aBlockSize-1 do begin
     Side:=Right^[Index];
     Mid:=(Left^[Index]*2) or (Side and 1);
     Left^[Index]:=PasLLMAudioShiftRight64(Mid+Side,1);
     Right^[Index]:=PasLLMAudioShiftRight64(Mid-Side,1);
    end;
   end;
   else begin
   end;
  end;
 end;

 // The count announced not to be passed
 if (fTotalFrames>0) and ((TPasLLMInt64(fFrames)+aBlockSize)>fTotalFrames) then begin
  Fail;
 end;
 Reserve(TPasLLMInt64(fFrames)+aBlockSize);

 // Each sample within the bits of the stream, out as an integer or scaled to a float
 Maximum:=(TPasLLMInt64(1) shl (fBitsPerSample-1))-1;
 Minimum:=(-Maximum)-1;
 Scale:=1.0/TPasLLMDouble(TPasLLMInt64(1) shl (fBitsPerSample-1));
 FillChar(Pointers,SizeOf(TPasLLMFLACSamplePointers),#0);
 for Channel:=0 to fChannels-1 do begin
  Samples:=@fBlock[Channel][0];
  Pointers[Channel]:=Samples;
  if fIntegers then begin
   Integers:=@fIntegerSamples[(Channel*fCapacity)+fFrames];
   for Index:=0 to aBlockSize-1 do begin
    Value:=Samples^[Index];
    if (Value<Minimum) or (Value>Maximum) then begin
     Fail;
    end;
    Integers^[Index]:=TPasLLMInt32(Value);
   end;
  end else begin
   Floats:=@fAudio.Samples[(Channel*fCapacity)+fFrames];
   for Index:=0 to aBlockSize-1 do begin
    Value:=Samples^[Index];
    if (Value<Minimum) or (Value>Maximum) then begin
     Fail;
    end;
    Floats^[Index]:=TPasLLMDouble(Value)*Scale;
   end;
  end;
 end;

 // The MD5 over the samples interleaved, each in little-endian whole bytes
 if fHasMD5 then begin
  BytesPerSample:=(fBitsPerSample+7) shr 3;
  if length(fMD5Bytes)<((aBlockSize*fChannels)*BytesPerSample) then begin
   SetLength(fMD5Bytes,(aBlockSize*fChannels)*BytesPerSample);
  end;
  Bytes:=@fMD5Bytes[0];
  ByteIndex:=0;
  for Index:=0 to aBlockSize-1 do begin
   for Channel:=0 to fChannels-1 do begin
    Value:=Pointers[Channel]^[Index];
    Bytes^[ByteIndex]:=TPasLLMUInt8(Value and $ff);
    if BytesPerSample>1 then begin
     Bytes^[ByteIndex+1]:=TPasLLMUInt8((Value shr 8) and $ff);
     if BytesPerSample>2 then begin
      Bytes^[ByteIndex+2]:=TPasLLMUInt8((Value shr 16) and $ff);
      if BytesPerSample>3 then begin
       Bytes^[ByteIndex+3]:=TPasLLMUInt8((Value shr 24) and $ff);
      end;
     end;
    end;
    inc(ByteIndex,BytesPerSample);
   end;
  end;
  fMD5.Update(@fMD5Bytes[0],ByteIndex);
 end;

 inc(fFrames,aBlockSize);

end;

// The count announced reached, the rate known, the MD5 matched, the channels moved together.
procedure TPasLLMFLACDecoder.FinishOutput;
var Digest:TPasLLMFLACMD5Digest;
    Channel:TPasLLMInt32;
begin

 if ((fTotalFrames>0) and (fFrames<>fTotalFrames)) or (fSampleRate<=0) then begin
  Fail;
 end;
 if fHasMD5 then begin
  fMD5.Finish(Digest);
  if not CompareMem(@Digest[0],@fMD5Expected[0],SizeOf(TPasLLMFLACMD5Digest)) then begin
   Fail;
  end;
 end;

 // The channels side by side without room between them
 if fCapacity<>fFrames then begin
  if fIntegers then begin
   if fFrames>0 then begin
    for Channel:=1 to fChannels-1 do begin
     Move(fIntegerSamples[Channel*fCapacity],fIntegerSamples[Channel*fFrames],fFrames*SizeOf(TPasLLMInt32));
    end;
   end;
   SetLength(fIntegerSamples,fFrames*fChannels);
  end else begin
   if fFrames>0 then begin
    for Channel:=1 to fChannels-1 do begin
     Move(fAudio.Samples[Channel*fCapacity],fAudio.Samples[Channel*fFrames],fFrames*SizeOf(TPasLLMFloat));
    end;
   end;
   SetLength(fAudio.Samples,fFrames*fChannels);
  end;
  fCapacity:=fFrames;
 end;
 if not fIntegers then begin
  fAudio.SampleRate:=fSampleRate;
  fAudio.Channels:=fChannels;
  fAudio.Frames:=fFrames;
 end;

end;

function TPasLLMFLACDecoder.Decode(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aIntegers:boolean):boolean;
var Data:PPasLLMUInt8Array;
begin
 result:=false;
 Clear;
 fIntegers:=aIntegers;
 Data:=aData;
 if (not assigned(Data)) or (aSize<4) then begin
  exit;
 end;
 try
  if (Data^[0]=ord('O')) and (Data^[1]=ord('g')) and (Data^[2]=ord('g')) and (Data^[3]=ord('S')) then begin
   DecodeOgg(Data,aSize);
  end else begin
   DecodeNative(Data,aSize);
  end;
  result:=true;
 except
  Clear;
  fIntegers:=aIntegers;
  result:=false;
 end;
 fData:=nil;
 fSize:=0;
 fOggFrames:=nil;
 fMD5Bytes:=nil;
end;

{ TPasLLMFLACEncoder }

constructor TPasLLMFLACEncoder.Create(const aSampleRate,aChannels,aBits:TPasLLMInt32;const aAnnouncedFrames:TPasLLMInt64;
                                      const aLevel:TPasLLMInt32;const aTags:TPasLLMAudioTags);
var Index:TPasLLMInt32;
begin
 inherited Create;
 if (aChannels<1) or (aChannels>8) then begin
  raise EPasLLMFLAC.Create('FLAC: 1 to 8 channels');
 end;
 if (aBits<4) or (aBits>32) then begin
  raise EPasLLMFLAC.Create('FLAC: 4 to 32 bits');
 end;
 if (aSampleRate<1) or (aSampleRate>1048575) then begin
  raise EPasLLMFLAC.Create('FLAC: a sample rate of 1 to 1048575 Hz');
 end;
 fOutput:=nil;
 fOutputSize:=0;
 fSampleRate:=aSampleRate;
 fChannels:=aChannels;
 fBits:=aBits;
 if aLevel<MinimumLevel then begin
  fLevel:=MinimumLevel;
 end else if aLevel>MaximumLevel then begin
  fLevel:=MaximumLevel;
 end else begin
  fLevel:=aLevel;
 end;
 if aAnnouncedFrames>0 then begin
  fAnnouncedFrames:=aAnnouncedFrames;
 end else begin
  fAnnouncedFrames:=0;
 end;
 fTotalFrames:=0;
 fFrameNumber:=0;
 fMinimumFrameSize:=-1;
 fMaximumFrameSize:=0;
 fFrameOffsets:=nil;
 fFrameSampleCounts:=nil;
 fCountFrames:=0;
 fBytes:=nil;
 fByteCount:=0;
 fAccumulator:=0;
 fAccumulatorBits:=0;
 fFinished:=false;
 fWindow:=nil;
 fWindowSize:=-1;

 // What the level asks for
 fBlockSize:=BlockSizeOfLevel(fLevel);
 case fLevel of
  0,1,2:begin
   fMaximumLPCOrder:=0;
   fMaximumPartitionOrder:=3;
  end;
  3:begin
   fMaximumLPCOrder:=6;
   fMaximumPartitionOrder:=4;
  end;
  4:begin
   fMaximumLPCOrder:=8;
   fMaximumPartitionOrder:=4;
  end;
  5:begin
   fMaximumLPCOrder:=8;
   fMaximumPartitionOrder:=5;
  end;
  6:begin
   fMaximumLPCOrder:=8;
   fMaximumPartitionOrder:=6;
  end;
  else begin
   fMaximumLPCOrder:=12;
   fMaximumPartitionOrder:=6;
  end;
 end;
 case fLevel of
  0:begin
   fStereoSearch:=0;
  end;
  1,3,4,5:begin
   fStereoSearch:=1;
  end;
  else begin
   fStereoSearch:=2;
  end;
 end;
 fExhaustive:=fLevel in [2,7,8];
 fPrecisionSearch:=fLevel=8;

 // The room of a block
 for Index:=0 to 7 do begin
  fBlock[Index]:=nil;
  fResiduals[Index]:=nil;
 end;
 for Index:=0 to fChannels-1 do begin
  SetLength(fBlock[Index],fBlockSize);
  SetLength(fResiduals[Index],fBlockSize);
 end;
 for Index:=0 to 3 do begin
  fSignals[Index]:=nil;
  fStereoResiduals[Index]:=nil;
  if fChannels=2 then begin
   SetLength(fSignals[Index],fBlockSize);
   SetLength(fStereoResiduals[Index],fBlockSize);
  end;
 end;
 SetLength(fShifted,fBlockSize);
 SetLength(fWorkResidual,fBlockSize);
 SetLength(fCandidateResidual,fBlockSize);
 SetLength(fWindowed,fBlockSize);
 SetLength(fZigZag,fBlockSize);
 SetLength(fBytes,((fBlockSize*fChannels)*4)+4096);
 SetLength(fMD5Bytes,(fBlockSize*fChannels)*3);
 fBlockFill:=0;
 fMD5.Start;

 // The marker and the blocks of metadata: STREAMINFO for now, the seek table with placeholders, the comments
 PutBits(ord('f'),8);
 PutBits(ord('L'),8);
 PutBits(ord('a'),8);
 PutBits(ord('C'),8);
 WriteStreamInfo;
 if fAnnouncedFrames>0 then begin
  fCountSeekPoints:=((fAnnouncedFrames div (TPasLLMInt64(fSampleRate)*SeekPointSeconds))+1);
 end else begin
  fCountSeekPoints:=0;
 end;
 fSeekTablePosition:=fByteCount;
 if fCountSeekPoints>0 then begin
  WriteSeekTable;
 end;
 WriteComments(PasLLMAudioTagsComments(aTags));
 Append(@fBytes[0],fByteCount);
 fByteCount:=0;
 fFirstFramePosition:=fOutputSize;
end;

destructor TPasLLMFLACEncoder.Destroy;
begin
 fOutput:=nil;
 fFrameOffsets:=nil;
 fFrameSampleCounts:=nil;
 fBytes:=nil;
 inherited Destroy;
end;

class function TPasLLMFLACEncoder.BlockSizeOfLevel(const aLevel:TPasLLMInt32):TPasLLMInt32;
begin
 if aLevel<=2 then begin
  result:=1152;
 end else begin
  result:=4096;
 end;
end;

procedure TPasLLMFLACEncoder.Append(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
begin
 if aSize<=0 then begin
  exit;
 end;
 if (fOutputSize+aSize)>length(fOutput) then begin
  SetLength(fOutput,((fOutputSize+aSize)*2)+4096);
 end;
 Move(aData^,fOutput[fOutputSize],aSize);
 inc(fOutputSize,aSize);
end;

// aSize bytes written over the stream at aPosition, which must lie within it.
procedure TPasLLMFLACEncoder.Patch(const aPosition:TPasLLMInt64;const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
begin
 if (aSize>0) and (aPosition>=0) and ((aPosition+aSize)<=fOutputSize) then begin
  Move(aData^,fOutput[aPosition],aSize);
 end;
end;

procedure TPasLLMFLACEncoder.PutByte(const aValue:TPasLLMUInt8);
begin
 if fByteCount>=length(fBytes) then begin
  SetLength(fBytes,(fByteCount*2)+4096);
 end;
 fBytes[fByteCount]:=aValue;
 inc(fByteCount);
end;

// aCount bits of aValue, the highest first
procedure TPasLLMFLACEncoder.PutBits(const aValue:TPasLLMUInt64;const aCount:TPasLLMInt32);
begin
 if aCount<=0 then begin
  exit;
 end;
 if aCount>32 then begin
  PutBits(aValue shr 32,aCount-32);
  PutBits(aValue and TPasLLMUInt64($ffffffff),32);
  exit;
 end;
 fAccumulator:=(fAccumulator shl aCount) or (aValue and ((TPasLLMUInt64(1) shl aCount)-1));
 inc(fAccumulatorBits,aCount);
 while fAccumulatorBits>=8 do begin
  dec(fAccumulatorBits,8);
  PutByte(TPasLLMUInt8(fAccumulator shr fAccumulatorBits));
 end;
 fAccumulator:=fAccumulator and ((TPasLLMUInt64(1) shl fAccumulatorBits)-1);
end;

procedure TPasLLMFLACEncoder.PutSigned(const aValue:TPasLLMInt64;const aCount:TPasLLMInt32);
begin
 PutBits(TPasLLMUInt64(aValue),aCount);
end;

// aZeros zero bits and a one
procedure TPasLLMFLACEncoder.PutUnary(const aZeros:TPasLLMUInt32);
var Zeros:TPasLLMUInt32;
begin
 Zeros:=aZeros;
 while Zeros>=32 do begin
  PutBits(0,32);
  dec(Zeros,32);
 end;
 PutBits(1,Zeros+1);
end;

// A number in the coding of UTF-8, extended to 36 bits
procedure TPasLLMFLACEncoder.PutCodedNumber(const aValue:TPasLLMUInt64);
var Continuations,Index:TPasLLMInt32;
    First:TPasLLMUInt64;
begin
 if aValue<$80 then begin
  PutBits(aValue,8);
  exit;
 end;
 if aValue<$800 then begin
  Continuations:=1;
  First:=$c0;
 end else if aValue<$10000 then begin
  Continuations:=2;
  First:=$e0;
 end else if aValue<$200000 then begin
  Continuations:=3;
  First:=$f0;
 end else if aValue<$4000000 then begin
  Continuations:=4;
  First:=$f8;
 end else if aValue<$80000000 then begin
  Continuations:=5;
  First:=$fc;
 end else begin
  Continuations:=6;
  First:=$fe;
 end;
 PutBits(First or (aValue shr (6*Continuations)),8);
 for Index:=Continuations-1 downto 0 do begin
  PutBits($80 or ((aValue shr (6*Index)) and $3f),8);
 end;
end;

procedure TPasLLMFLACEncoder.AlignToByte;
begin
 if fAccumulatorBits>0 then begin
  PutBits(0,8-fAccumulatorBits);
 end;
end;

procedure TPasLLMFLACEncoder.WriteMetadataBlockHeader(const aLast:boolean;const aType:TPasLLMInt32;const aLength:TPasLLMInt32);
begin
 if aLast then begin
  PutBits(1,1);
 end else begin
  PutBits(0,1);
 end;
 PutBits(aType,7);
 PutBits(aLength,24);
end;

// STREAMINFO: the sizes of the blocks and the frames, the rate, the channels, the bits, the count of the samples per
// channel and their MD5, the last two nought until Finish knows them
procedure TPasLLMFLACEncoder.WriteStreamInfo;
var Hash:TPasLLMFLACMD5Digest;
    Index:TPasLLMInt32;
begin
 WriteMetadataBlockHeader(false,FLACMetadataStreamInfo,FLACStreamInfoSize);
 PutBits(fBlockSize,16);
 PutBits(fBlockSize,16);
 if fMinimumFrameSize>0 then begin
  PutBits(fMinimumFrameSize,24);
 end else begin
  PutBits(0,24);
 end;
 PutBits(fMaximumFrameSize,24);
 PutBits(fSampleRate,20);
 PutBits(fChannels-1,3);
 PutBits(fBits-1,5);
 PutBits(fTotalFrames,36);
 if fFinished then begin
  fMD5.Finish(Hash);
 end else begin
  FillChar(Hash,SizeOf(Hash),#0);
 end;
 for Index:=0 to 15 do begin
  PutBits(Hash[Index],8);
 end;
end;

// The seek table: a point every SeekPointSeconds, at the frame that holds that sample - the number of its first
// sample, its place behind the metadata and its samples -, the points not reached placeholders
procedure TPasLLMFLACEncoder.WriteSeekTable;
var Index,Point:TPasLLMInt32;
    Target,Frame,LastFrame:TPasLLMInt64;
begin
 WriteMetadataBlockHeader(false,FLACMetadataSeekTable,fCountSeekPoints*18);
 Point:=0;
 LastFrame:=-1;
 if fFinished then begin
  for Index:=0 to fCountSeekPoints-1 do begin
   Target:=(TPasLLMInt64(Index)*fSampleRate)*SeekPointSeconds;
   if Target>=fTotalFrames then begin
    break;
   end;
   Frame:=Target div fBlockSize;
   if (Frame>=fCountFrames) or (Frame=LastFrame) then begin
    continue;
   end;
   PutBits(TPasLLMUInt64(Frame)*TPasLLMUInt64(fBlockSize),64);
   PutBits(TPasLLMUInt64(fFrameOffsets[Frame]),64);
   PutBits(TPasLLMUInt64(fFrameSampleCounts[Frame]),16);
   LastFrame:=Frame;
   inc(Point);
  end;
 end;
 for Index:=Point to fCountSeekPoints-1 do begin
  PutBits(FLACSeekPointPlaceholder,64);
  PutBits(0,64);
  PutBits(0,16);
 end;
end;

// The block of comments, little endian unlike the rest: the vendor, the count, each "NAME=value"; the last block of
// metadata
procedure TPasLLMFLACEncoder.WriteComments(const aComments:TPasLLMAudioTagComments);
var BlockLength,Index,Count,CharIndex,NameLength,ValueLength:TPasLLMInt32;
    Entries:TPasLLMUTF8StringDynamicArray;
    Entry:TPasLLMUTF8String;

 procedure PutLittle32(const aValue:TPasLLMUInt32);
 begin
  PutBits(aValue and $ff,8);
  PutBits((aValue shr 8) and $ff,8);
  PutBits((aValue shr 16) and $ff,8);
  PutBits((aValue shr 24) and $ff,8);
 end;

 procedure PutString(const aText:TPasLLMUTF8String);
 var TextIndex:TPasLLMInt32;
 begin
  PutLittle32(length(aText));
  for TextIndex:=1 to length(aText) do begin
   PutBits(ord(aText[TextIndex]),8);
  end;
 end;

begin

 // Each comment as its name, in printable ASCII without "=", an equals sign and its value
 Entries:=nil;
 Count:=0;
 SetLength(Entries,length(aComments));
 for Index:=0 to length(aComments)-1 do begin
  NameLength:=length(aComments[Index].Name);
  ValueLength:=length(aComments[Index].Value);
  if (NameLength=0) or (ValueLength=0) then begin
   continue;
  end;
  Entry:='';
  SetLength(Entry,(NameLength+1)+ValueLength);
  Move(aComments[Index].Name[1],Entry[1],NameLength);
  for CharIndex:=1 to NameLength do begin
   if (Entry[CharIndex]<' ') or (Entry[CharIndex]>'}') or (Entry[CharIndex]='=') then begin
    Entry[CharIndex]:='_';
   end;
  end;
  Entry[NameLength+1]:='=';
  Move(aComments[Index].Value[1],Entry[NameLength+2],ValueLength);
  Entries[Count]:=Entry;
  inc(Count);
 end;

 // The block
 BlockLength:=(4+length(FLACVendor))+4;
 for Index:=0 to Count-1 do begin
  inc(BlockLength,4+length(Entries[Index]));
 end;
 WriteMetadataBlockHeader(true,FLACMetadataVorbisComment,BlockLength);
 PutString(FLACVendor);
 PutLittle32(Count);
 for Index:=0 to Count-1 do begin
  PutString(Entries[Index]);
 end;

end;

// The Tukey window of half its length tapered, for a block of aCount samples
procedure TPasLLMFLACEncoder.UpdateWindow(const aCount:TPasLLMInt32);
var Index:TPasLLMInt32;
    Width:TPasLLMDouble;
begin
 if fWindowSize=aCount then begin
  exit;
 end;
 fWindowSize:=aCount;
 SetLength(fWindow,aCount);
 Width:=0.25*(aCount-1);
 for Index:=0 to aCount-1 do begin
  if (Width>0.0) and (Index<Width) then begin
   fWindow[Index]:=0.5*(1.0-cos((FLACPi*Index)/Width));
  end else if (Width>0.0) and (Index>((aCount-1)-Width)) then begin
   fWindow[Index]:=0.5*(1.0-cos((FLACPi*((aCount-1)-Index))/Width));
  end else begin
   fWindow[Index]:=1.0;
  end;
 end;
end;

// The bits of the residual of a predictor of aOrder over a block of aCount in Rice partitions: the order of the
// partitions and the parameter of each chosen, each by the estimate n*(k+1)+(sum>>k) of its bits
function TPasLLMFLACEncoder.RiceCost(const aResidual:TPasLLMInt32DynamicArray;const aCount,aOrder,aMaximumPartitionOrder:TPasLLMInt32;var aSubframe:TPasLLMFLACEncoderSubframe):TPasLLMInt64;
var MaximumOrder,PartitionOrder,Partition,Partitions,Index,Parameter,BestParameter,PartitionStart,PartitionStop:TPasLLMInt32;
    Sums:TPasLLMFLACEncoderSums;
    Counts:TPasLLMFLACEncoderCounts;
    Parameters:TPasLLMFLACEncoderParameters;
    Cost,BestCost,Total,BestTotal:TPasLLMInt64;
    Wide:boolean;
begin

 // The finest order the block allows: its size a multiple of the partitions, the first of them longer than the
 // predictor
 MaximumOrder:=0;
 while (MaximumOrder<aMaximumPartitionOrder) and
       ((aCount and ((1 shl (MaximumOrder+1))-1))=0) and
       ((aCount shr (MaximumOrder+1))>aOrder) do begin
  inc(MaximumOrder);
 end;

 // The folded residual, and its sums in the finest partitions
 for Index:=0 to (aCount-aOrder)-1 do begin
  fZigZag[Index]:=TPasLLMInt32(FLACZigZag(aResidual[Index]));
 end;
 Partitions:=1 shl MaximumOrder;
 FillChar(Sums,Partitions*SizeOf(TPasLLMUInt64),#0);
 FillChar(Counts,Partitions*SizeOf(TPasLLMInt64),#0);
 FillChar(Parameters,Partitions*SizeOf(TPasLLMInt32),#0);
 for Partition:=0 to Partitions-1 do begin
  if Partition=0 then begin
   PartitionStart:=0;
  end else begin
   PartitionStart:=(Partition*(aCount shr MaximumOrder))-aOrder;
  end;
  PartitionStop:=((Partition+1)*(aCount shr MaximumOrder))-aOrder;
  Sums[Partition]:=0;
  for Index:=PartitionStart to PartitionStop-1 do begin
   inc(Sums[Partition],TPasLLMUInt32(fZigZag[Index]));
  end;
  Counts[Partition]:=PartitionStop-PartitionStart;
 end;

 // From the finest order to one partition, each partition with its best parameter
 BestTotal:=high(TPasLLMInt64);
 PartitionOrder:=MaximumOrder;
 while PartitionOrder>=0 do begin
  Partitions:=1 shl PartitionOrder;
  Total:=0;
  Wide:=false;
  for Partition:=0 to Partitions-1 do begin
   BestParameter:=0;
   BestCost:=high(TPasLLMInt64);
   for Parameter:=0 to 30 do begin
    Cost:=(Counts[Partition]*(Parameter+1))+TPasLLMInt64(Sums[Partition] shr Parameter);
    if Cost<BestCost then begin
     BestCost:=Cost;
     BestParameter:=Parameter;
    end;
    if (Sums[Partition] shr Parameter)=0 then begin
     break;
    end;
   end;
   Parameters[Partition]:=BestParameter;
   if BestParameter>=FLACRiceEscape4 then begin
    Wide:=true;
   end;
   inc(Total,BestCost);
  end;
  if Wide then begin
   inc(Total,(2+4)+(Partitions*5));
  end else begin
   inc(Total,(2+4)+(Partitions*4));
  end;
  if Total<BestTotal then begin
   BestTotal:=Total;
   aSubframe.PartitionOrder:=PartitionOrder;
   if Wide then begin
    aSubframe.Method:=1;
   end else begin
    aSubframe.Method:=0;
   end;
   for Partition:=0 to Partitions-1 do begin
    aSubframe.Parameters[Partition]:=Parameters[Partition];
   end;
  end;

  // The sums of the next coarser order
  if PartitionOrder>0 then begin
   for Partition:=0 to (Partitions shr 1)-1 do begin
    Sums[Partition]:=Sums[Partition*2]+Sums[(Partition*2)+1];
    Counts[Partition]:=Counts[Partition*2]+Counts[(Partition*2)+1];
   end;
  end;
  dec(PartitionOrder);
 end;
 result:=BestTotal;

end;

// The residual of the fixed predictor of aOrder; false where a value would not fit 32 bits (an absolute value below
// 2^31, as RFC 9639 requires)
function TPasLLMFLACEncoder.FixedResidual(const aSignal:TPasLLMFLACSamples;const aCount,aOrder:TPasLLMInt32;var aResidual:TPasLLMInt32DynamicArray):boolean;
var Index:TPasLLMInt32;
    Value:TPasLLMInt64;
begin
 result:=true;
 for Index:=aOrder to aCount-1 do begin
  case aOrder of
   0:begin
    Value:=aSignal[Index];
   end;
   1:begin
    Value:=TPasLLMInt64(aSignal[Index])-aSignal[Index-1];
   end;
   2:begin
    Value:=(TPasLLMInt64(aSignal[Index])-(2*TPasLLMInt64(aSignal[Index-1])))+aSignal[Index-2];
   end;
   3:begin
    Value:=((TPasLLMInt64(aSignal[Index])-(3*TPasLLMInt64(aSignal[Index-1])))+(3*TPasLLMInt64(aSignal[Index-2])))-aSignal[Index-3];
   end;
   else begin
    Value:=(((TPasLLMInt64(aSignal[Index])-(4*TPasLLMInt64(aSignal[Index-1])))+(6*TPasLLMInt64(aSignal[Index-2])))-(4*TPasLLMInt64(aSignal[Index-3])))+aSignal[Index-4];
   end;
  end;
  if (Value<-2147483647) or (Value>2147483647) then begin
   result:=false;
   exit;
  end;
  aResidual[Index-aOrder]:=Value;
 end;
end;

// The residual of the linear predictor of aOrder with its coefficients and shift, the prediction summed in 64 bits;
// false where a value would not fit 32 bits (an absolute value below 2^31, as RFC 9639 requires)
function TPasLLMFLACEncoder.LPCResidual(const aSignal:TPasLLMFLACSamples;const aCount,aOrder,aShift:TPasLLMInt32;const aCoefficients:TPasLLMFLACCoefficients;var aResidual:TPasLLMInt32DynamicArray):boolean;
var Index,CoefficientIndex:TPasLLMInt32;
    Sum,Value:TPasLLMInt64;
begin
 result:=true;
 for Index:=aOrder to aCount-1 do begin
  Sum:=0;
  for CoefficientIndex:=0 to aOrder-1 do begin
   inc(Sum,TPasLLMInt64(aCoefficients[CoefficientIndex])*aSignal[(Index-1)-CoefficientIndex]);
  end;
  Value:=aSignal[Index]-PasLLMAudioShiftRight64(Sum,aShift);
  if (Value<-2147483647) or (Value>2147483647) then begin
   result:=false;
   exit;
  end;
  aResidual[Index-aOrder]:=Value;
 end;
end;

// The coefficients of a predictor in aPrecision bits with a shift of 0 to 15, rounded with the error carried on to
// the next one; false where they do not fit
function TPasLLMFLACEncoder.Quantize(const aPredictor:array of TPasLLMDouble;const aOrder,aPrecision:TPasLLMInt32;out aCoefficients:TPasLLMFLACCoefficients;out aShift:TPasLLMInt32):boolean;
var Index,Exponent,Limit:TPasLLMInt32;
    Largest,Error,Value:TPasLLMDouble;
    Quantized:TPasLLMInt64;
begin
 FillChar(aCoefficients,SizeOf(TPasLLMFLACCoefficients),#0);
 aShift:=0;
 Largest:=0.0;
 for Index:=0 to aOrder-1 do begin
  if abs(aPredictor[Index])>Largest then begin
   Largest:=abs(aPredictor[Index]);
  end;
 end;
 if Largest<=0.0 then begin
  result:=false;
  exit;
 end;
 Exponent:=FLACFrexpExponent(Largest);
 aShift:=(aPrecision-1)-Exponent;
 if aShift>15 then begin
  aShift:=15;
 end;
 if aShift<0 then begin
  result:=false;
  exit;
 end;
 Limit:=1 shl (aPrecision-1);
 Error:=0.0;
 for Index:=0 to aOrder-1 do begin
  Value:=(aPredictor[Index]*(1 shl aShift))+Error;
  Quantized:=round(Value);
  if Quantized>(Limit-1) then begin
   Quantized:=Limit-1;
  end else if Quantized<(-Limit) then begin
   Quantized:=-Limit;
  end;
  Error:=Value-Quantized;
  aCoefficients[Index]:=Quantized;
 end;
 result:=true;
end;

// The predictors of every order up to aMaximumOrder from the autocorrelation of the windowed block, and the error
// each leaves; false for a silent block
function TPasLLMFLACEncoder.LinearPredictors(const aSignal:TPasLLMFLACSamples;const aCount,aMaximumOrder:TPasLLMInt32;out aPredictors:TPasLLMFLACEncoderPredictors;out aErrors:TPasLLMFLACEncoderErrors):boolean;
var Index,Lag,Order,Inner:TPasLLMInt32;
    Autocorrelation:array[0..32] of TPasLLMDouble;
    Reflection:array[0..31] of TPasLLMDouble;
    Sum,Error,Value,Other:TPasLLMDouble;
begin
 FillChar(aPredictors,SizeOf(TPasLLMFLACEncoderPredictors),#0);
 FillChar(aErrors,SizeOf(TPasLLMFLACEncoderErrors),#0);
 FillChar(Autocorrelation,SizeOf(Autocorrelation),#0);
 FillChar(Reflection,SizeOf(Reflection),#0);
 UpdateWindow(aCount);
 for Index:=0 to aCount-1 do begin
  fWindowed[Index]:=aSignal[Index]*fWindow[Index];
 end;
 for Lag:=0 to aMaximumOrder do begin
  Sum:=0.0;
  for Index:=Lag to aCount-1 do begin
   Sum:=Sum+(fWindowed[Index]*fWindowed[Index-Lag]);
  end;
  Autocorrelation[Lag]:=Sum;
 end;
 if Autocorrelation[0]<=0.0 then begin
  result:=false;
  exit;
 end;

 // The recursion, the predictor of each order kept as it is reached
 Error:=Autocorrelation[0];
 aErrors[0]:=Error;
 for Order:=0 to aMaximumOrder-1 do begin
  Value:=-Autocorrelation[Order+1];
  for Inner:=0 to Order-1 do begin
   Value:=Value-(Reflection[Inner]*Autocorrelation[Order-Inner]);
  end;
  if Error<=0.0 then begin
   Value:=0.0;
  end else begin
   Value:=Value/Error;
  end;
  Reflection[Order]:=Value;
  for Inner:=0 to (Order div 2)-1 do begin
   Other:=Reflection[Inner];
   Reflection[Inner]:=Reflection[Inner]+(Value*Reflection[(Order-1)-Inner]);
   Reflection[(Order-1)-Inner]:=Reflection[(Order-1)-Inner]+(Value*Other);
  end;
  if (Order and 1)<>0 then begin
   Reflection[Order div 2]:=Reflection[Order div 2]+(Reflection[Order div 2]*Value);
  end;
  Error:=Error*(1.0-(Value*Value));
  if Error>0.0 then begin
   aErrors[Order+1]:=Error;
  end else begin
   aErrors[Order+1]:=0.0;
  end;
  for Inner:=0 to Order do begin
   aPredictors[Order+1,Inner]:=-Reflection[Inner];
  end;
 end;
 result:=true;
end;

// The bits the best fixed predictor of a signal takes, from the sums of its residuals of every order
function TPasLLMFLACEncoder.EstimateFixed(const aSignal:TPasLLMFLACSamples;const aCount:TPasLLMInt32):TPasLLMInt64;
var Index,Order,Parameter:TPasLLMInt32;
    Sums:array[0..4] of TPasLLMUInt64;
    Error0,Error1,Error2,Error3,Error4,Last0,Last1,Last2,Last3:TPasLLMInt64;
    Best,Cost,Count:TPasLLMInt64;
begin
 if aCount<=4 then begin
  result:=TPasLLMInt64(aCount)*fBits;
  exit;
 end;
 for Order:=0 to 4 do begin
  Sums[Order]:=0;
 end;
 Last0:=aSignal[3];
 Last1:=TPasLLMInt64(aSignal[3])-aSignal[2];
 Last2:=Last1-(TPasLLMInt64(aSignal[2])-aSignal[1]);
 Last3:=Last2-((TPasLLMInt64(aSignal[2])-aSignal[1])-(TPasLLMInt64(aSignal[1])-aSignal[0]));
 for Index:=4 to aCount-1 do begin
  Error0:=aSignal[Index];
  Error1:=Error0-Last0;
  Error2:=Error1-Last1;
  Error3:=Error2-Last2;
  Error4:=Error3-Last3;
  inc(Sums[0],TPasLLMUInt64(abs(Error0)));
  inc(Sums[1],TPasLLMUInt64(abs(Error1)));
  inc(Sums[2],TPasLLMUInt64(abs(Error2)));
  inc(Sums[3],TPasLLMUInt64(abs(Error3)));
  inc(Sums[4],TPasLLMUInt64(abs(Error4)));
  Last0:=Error0;
  Last1:=Error1;
  Last2:=Error2;
  Last3:=Error3;
 end;
 Count:=aCount-4;
 Best:=high(TPasLLMInt64);
 for Order:=0 to 4 do begin
  for Parameter:=0 to 30 do begin
   Cost:=(Count*(Parameter+1))+TPasLLMInt64((Sums[Order]*2) shr Parameter);
   if Cost<Best then begin
    Best:=Cost;
   end;
   if ((Sums[Order]*2) shr Parameter)=0 then begin
    break;
   end;
  end;
 end;
 result:=Best;
end;

// The subframe of aCount samples of aSignal in aBits that takes the fewest bits, its residual in aResidual; its bits
function TPasLLMFLACEncoder.AnalyzeSubframe(const aSignal:TPasLLMFLACSamples;const aCount,aBits:TPasLLMInt32;var aSubframe:TPasLLMFLACEncoderSubframe;var aResidual:TPasLLMInt32DynamicArray):TPasLLMInt64;
var Index,Wasted,Bits,Order,BestFixedOrder,Precision,BasePrecision,Shift,LowestPrecision,HighestPrecision,MaximumOrder,
    BestOrder,HighestFixedOrder:TPasLLMInt32;
    Sample:TPasLLMInt64;
    Combined:TPasLLMUInt64;
    Constant:boolean;
    Header,Cost,Best:TPasLLMInt64;
    Candidate:TPasLLMFLACEncoderSubframe;
    Predictors:TPasLLMFLACEncoderPredictors;
    Errors:TPasLLMFLACEncoderErrors;
    Coefficients:TPasLLMFLACCoefficients;
    Sums:array[0..4] of TPasLLMUInt64;
    Estimate,BestEstimate,Energy,Variance,BitsPerSample:TPasLLMDouble;

 // The candidate taken where it is the smallest so far, its residual with it
 procedure Take(const aCost:TPasLLMInt64);
 var Swap:TPasLLMInt32DynamicArray;
 begin
  if aCost<Best then begin
   Best:=aCost;
   aSubframe:=Candidate;
   aSubframe.Size:=aCost;
   Swap:=aResidual;
   aResidual:=fCandidateResidual;
   fCandidateResidual:=Swap;
  end;
 end;

begin
 FillChar(Candidate,SizeOf(TPasLLMFLACEncoderSubframe),#0);

 // A constant, and the low bits nought in every sample
 Constant:=true;
 Combined:=0;
 for Index:=0 to aCount-1 do begin
  Sample:=aSignal[Index];
  Combined:=Combined or TPasLLMUInt64(Sample);
  if Sample<>aSignal[0] then begin
   Constant:=false;
  end;
 end;
 FillChar(aSubframe,SizeOf(TPasLLMFLACEncoderSubframe),#0);
 aSubframe.Bits:=aBits;
 if Constant then begin
  aSubframe.Kind:=TPasLLMFLACEncoderSubframeKind.Constant;
  aSubframe.Size:=8+aBits;
  result:=aSubframe.Size;
  exit;
 end;
 Wasted:=0;
 while ((Combined and 1)=0) and (Wasted<(aBits-1)) do begin
  Combined:=Combined shr 1;
  inc(Wasted);
 end;
 Bits:=aBits-Wasted;
 for Index:=0 to aCount-1 do begin
  fShifted[Index]:=PasLLMAudioShiftRight64(aSignal[Index],Wasted);
 end;
 Header:=8+Wasted;

 // The samples verbatim
 aSubframe.Kind:=TPasLLMFLACEncoderSubframeKind.Verbatim;
 aSubframe.Bits:=Bits;
 aSubframe.Wasted:=Wasted;
 aSubframe.Size:=Header+(TPasLLMInt64(aCount)*Bits);
 Best:=aSubframe.Size;
 Candidate.Bits:=Bits;
 Candidate.Wasted:=Wasted;

 // The fixed predictors: every order where asked to, else the one with the smallest residual
 if fExhaustive then begin
  HighestFixedOrder:=aCount-1;
  if HighestFixedOrder>4 then begin
   HighestFixedOrder:=4;
  end;
  for Order:=0 to HighestFixedOrder do begin
   if FixedResidual(fShifted,aCount,Order,fCandidateResidual) then begin
    Candidate.Kind:=TPasLLMFLACEncoderSubframeKind.Fixed;
    Candidate.Order:=Order;
    Cost:=(Header+(TPasLLMInt64(Order)*Bits))+RiceCost(fCandidateResidual,aCount,Order,fMaximumPartitionOrder,Candidate);
    Take(Cost);
   end;
  end;
 end else begin
  BestFixedOrder:=0;
  if aCount>4 then begin
   for Order:=0 to 4 do begin
    Sums[Order]:=0;
   end;
   for Index:=4 to aCount-1 do begin
    inc(Sums[0],TPasLLMUInt64(abs(TPasLLMInt64(fShifted[Index]))));
    inc(Sums[1],TPasLLMUInt64(abs(TPasLLMInt64(fShifted[Index])-fShifted[Index-1])));
    inc(Sums[2],TPasLLMUInt64(abs((TPasLLMInt64(fShifted[Index])-(2*TPasLLMInt64(fShifted[Index-1])))+fShifted[Index-2])));
    inc(Sums[3],TPasLLMUInt64(abs(((TPasLLMInt64(fShifted[Index])-(3*TPasLLMInt64(fShifted[Index-1])))+(3*TPasLLMInt64(fShifted[Index-2])))-fShifted[Index-3])));
    inc(Sums[4],TPasLLMUInt64(abs((((TPasLLMInt64(fShifted[Index])-(4*TPasLLMInt64(fShifted[Index-1])))+(6*TPasLLMInt64(fShifted[Index-2])))-(4*TPasLLMInt64(fShifted[Index-3])))+fShifted[Index-4])));
   end;
   for Order:=1 to 4 do begin
    if Sums[Order]<Sums[BestFixedOrder] then begin
     BestFixedOrder:=Order;
    end;
   end;
  end;
  if FixedResidual(fShifted,aCount,BestFixedOrder,fCandidateResidual) then begin
   Candidate.Kind:=TPasLLMFLACEncoderSubframeKind.Fixed;
   Candidate.Order:=BestFixedOrder;
   Cost:=(Header+(TPasLLMInt64(BestFixedOrder)*Bits))+RiceCost(fCandidateResidual,aCount,BestFixedOrder,fMaximumPartitionOrder,Candidate);
   Take(Cost);
  end;
 end;

 // The linear predictors
 MaximumOrder:=aCount-1;
 if MaximumOrder>fMaximumLPCOrder then begin
  MaximumOrder:=fMaximumLPCOrder;
 end;
 if (MaximumOrder>0) and LinearPredictors(fShifted,aCount,MaximumOrder,Predictors,Errors) then begin

  // The precision of the coefficients after the size of the block
  if aCount<=192 then begin
   BasePrecision:=7;
  end else if aCount<=384 then begin
   BasePrecision:=8;
  end else if aCount<=576 then begin
   BasePrecision:=9;
  end else if aCount<=1152 then begin
   BasePrecision:=10;
  end else if aCount<=2304 then begin
   BasePrecision:=11;
  end else if aCount<=4608 then begin
   BasePrecision:=12;
  end else begin
   BasePrecision:=13;
  end;
  if fPrecisionSearch then begin
   LowestPrecision:=BasePrecision-1;
   if LowestPrecision<5 then begin
    LowestPrecision:=5;
   end;
   HighestPrecision:=BasePrecision+2;
   if HighestPrecision>15 then begin
    HighestPrecision:=15;
   end;
  end else begin
   LowestPrecision:=BasePrecision;
   HighestPrecision:=BasePrecision;
  end;

  // The order: every one where asked to, else the one the error of the recursion suggests
  if fExhaustive then begin
   BestOrder:=-1;
  end else begin
   Energy:=0.0;
   for Index:=0 to aCount-1 do begin
    Energy:=Energy+(TPasLLMDouble(fShifted[Index])*fShifted[Index]);
   end;
   BestOrder:=1;
   BestEstimate:=Infinity;
   for Order:=1 to MaximumOrder do begin
    if Errors[0]>0.0 then begin
     Variance:=(Errors[Order]/Errors[0])*(Energy/aCount);
     if Variance<FLACMinimumVariance then begin
      Variance:=FLACMinimumVariance;
     end;
    end else begin
     Variance:=FLACMinimumVariance;
    end;
    BitsPerSample:=(0.5*Log2(Variance))+1.0;
    if BitsPerSample<0.0 then begin
     BitsPerSample:=0.0;
    end;
    Estimate:=((aCount-Order)*BitsPerSample)+(Order*(BasePrecision+Bits));
    if Estimate<BestEstimate then begin
     BestEstimate:=Estimate;
     BestOrder:=Order;
    end;
   end;
  end;
  for Order:=1 to MaximumOrder do begin
   if (BestOrder>0) and (Order<>BestOrder) then begin
    continue;
   end;
   for Precision:=LowestPrecision to HighestPrecision do begin
    if Quantize(Predictors[Order],Order,Precision,Coefficients,Shift) and
       LPCResidual(fShifted,aCount,Order,Shift,Coefficients,fCandidateResidual) then begin
     Candidate.Kind:=TPasLLMFLACEncoderSubframeKind.LPC;
     Candidate.Order:=Order;
     Candidate.Precision:=Precision;
     Candidate.Shift:=Shift;
     Candidate.Coefficients:=Coefficients;
     Cost:=((((Header+(TPasLLMInt64(Order)*Bits))+4)+5)+(TPasLLMInt64(Order)*Precision))+
           RiceCost(fCandidateResidual,aCount,Order,fMaximumPartitionOrder,Candidate);
     Take(Cost);
    end;
   end;
  end;
 end;
 result:=Best;
end;

// A subframe written as AnalyzeSubframe chose it
procedure TPasLLMFLACEncoder.WriteSubframe(const aSignal:TPasLLMFLACSamples;const aCount:TPasLLMInt32;const aSubframe:TPasLLMFLACEncoderSubframe;const aResidual:TPasLLMInt32DynamicArray);
var Index,Partition,Partitions,PartitionStart,PartitionStop,Parameter,ParameterBits:TPasLLMInt32;
    Value:TPasLLMUInt32;
begin

 // Its kind, and the low bits left out
 PutBits(0,1);
 case aSubframe.Kind of
  TPasLLMFLACEncoderSubframeKind.Constant:begin
   PutBits(0,6);
  end;
  TPasLLMFLACEncoderSubframeKind.Verbatim:begin
   PutBits(1,6);
  end;
  TPasLLMFLACEncoderSubframeKind.Fixed:begin
   PutBits(8 or aSubframe.Order,6);
  end;
  else begin
   PutBits(32 or (aSubframe.Order-1),6);
  end;
 end;
 if aSubframe.Wasted>0 then begin
  PutBits(1,1);
  PutUnary(aSubframe.Wasted-1);
 end else begin
  PutBits(0,1);
 end;

 case aSubframe.Kind of
  TPasLLMFLACEncoderSubframeKind.Constant:begin
   PutSigned(aSignal[0],aSubframe.Bits);
  end;
  TPasLLMFLACEncoderSubframeKind.Verbatim:begin
   for Index:=0 to aCount-1 do begin
    PutSigned(PasLLMAudioShiftRight64(aSignal[Index],aSubframe.Wasted),aSubframe.Bits);
   end;
  end;
  else begin

   // The samples before the prediction, the coefficients of a linear one
   for Index:=0 to aSubframe.Order-1 do begin
    PutSigned(PasLLMAudioShiftRight64(aSignal[Index],aSubframe.Wasted),aSubframe.Bits);
   end;
   if aSubframe.Kind=TPasLLMFLACEncoderSubframeKind.LPC then begin
    PutBits(aSubframe.Precision-1,4);
    PutSigned(aSubframe.Shift,5);
    for Index:=0 to aSubframe.Order-1 do begin
     PutSigned(aSubframe.Coefficients[Index],aSubframe.Precision);
    end;
   end;

   // The residual in its partitions
   PutBits(aSubframe.Method,2);
   PutBits(aSubframe.PartitionOrder,4);
   if aSubframe.Method=1 then begin
    ParameterBits:=5;
   end else begin
    ParameterBits:=4;
   end;
   Partitions:=1 shl aSubframe.PartitionOrder;
   for Partition:=0 to Partitions-1 do begin
    if Partition=0 then begin
     PartitionStart:=0;
    end else begin
     PartitionStart:=(Partition*(aCount shr aSubframe.PartitionOrder))-aSubframe.Order;
    end;
    PartitionStop:=((Partition+1)*(aCount shr aSubframe.PartitionOrder))-aSubframe.Order;
    Parameter:=aSubframe.Parameters[Partition];
    PutBits(Parameter,ParameterBits);
    for Index:=PartitionStart to PartitionStop-1 do begin
     Value:=FLACZigZag(aResidual[Index]);
     PutUnary(Value shr Parameter);
     if Parameter>0 then begin
      PutBits(Value and ((TPasLLMUInt32(1) shl Parameter)-1),Parameter);
     end;
    end;
   end;

  end;
 end;
end;

// The block gathered as one frame: its header, a subframe per channel or the two of the stereo coding chosen, the
// check sums
procedure TPasLLMFLACEncoder.EncodeFrame(const aCount:TPasLLMInt32);
var Index,Channel,Assignment,BlockSizeCode,RateCode,SizeCode,HeaderEnd:TPasLLMInt32;
    Costs:array[0..3] of TPasLLMInt64;
    Cost,Best,Left,Right:TPasLLMInt64;
    CRC8:TPasLLMUInt8;
    CRC16:TPasLLMUInt16;
    FrameSize:TPasLLMInt64;

 // The first and the second signal of a stereo coding
 function FirstOf(const aAssignment:TPasLLMInt32):TPasLLMInt32;
 begin
  case aAssignment of
   FLACChannelLeftSide:begin
    result:=0;
   end;
   FLACChannelSideRight:begin
    result:=2;
   end;
   FLACChannelMidSide:begin
    result:=3;
   end;
   else begin
    result:=0;
   end;
  end;
 end;

 function SecondOf(const aAssignment:TPasLLMInt32):TPasLLMInt32;
 begin
  case aAssignment of
   FLACChannelLeftSide:begin
    result:=2;
   end;
   FLACChannelSideRight:begin
    result:=1;
   end;
   FLACChannelMidSide:begin
    result:=2;
   end;
   else begin
    result:=1;
   end;
  end;
 end;

 function BitsOf(const aSignal:TPasLLMInt32):TPasLLMInt32;
 begin
  if aSignal=2 then begin
   result:=fBits+1;
  end else begin
   result:=fBits;
  end;
 end;

begin
 fByteCount:=0;
 fAccumulator:=0;
 fAccumulatorBits:=0;

 // The subframes, and for two channels the coding which takes the fewest bits; side and mid in 64 bits, as the side
 // channel of 32-bit samples has 33 bits
 Assignment:=FLACChannelIndependent+(fChannels-1);
 if fChannels=2 then begin
  for Index:=0 to aCount-1 do begin
   Left:=fBlock[0][Index];
   Right:=fBlock[1][Index];
   fSignals[0][Index]:=Left;
   fSignals[1][Index]:=Right;
   fSignals[2][Index]:=Left-Right;
   fSignals[3][Index]:=PasLLMAudioShiftRight64(Left+Right,1);
  end;
  case fStereoSearch of
   0:begin
    Costs[0]:=AnalyzeSubframe(fSignals[0],aCount,fBits,fStereoSubframes[0],fStereoResiduals[0]);
    Costs[1]:=AnalyzeSubframe(fSignals[1],aCount,fBits,fStereoSubframes[1],fStereoResiduals[1]);
    Assignment:=FLACChannelIndependent+1;
   end;
   1:begin
    for Index:=0 to 3 do begin
     Costs[Index]:=EstimateFixed(fSignals[Index],aCount);
    end;
    Best:=Costs[0]+Costs[1];
    Assignment:=FLACChannelIndependent+1;
    if (Costs[0]+Costs[2])<Best then begin
     Best:=Costs[0]+Costs[2];
     Assignment:=FLACChannelLeftSide;
    end;
    if (Costs[2]+Costs[1])<Best then begin
     Best:=Costs[2]+Costs[1];
     Assignment:=FLACChannelSideRight;
    end;
    if (Costs[3]+Costs[2])<Best then begin
     Assignment:=FLACChannelMidSide;
    end;
    AnalyzeSubframe(fSignals[FirstOf(Assignment)],aCount,BitsOf(FirstOf(Assignment)),fStereoSubframes[FirstOf(Assignment)],fStereoResiduals[FirstOf(Assignment)]);
    AnalyzeSubframe(fSignals[SecondOf(Assignment)],aCount,BitsOf(SecondOf(Assignment)),fStereoSubframes[SecondOf(Assignment)],fStereoResiduals[SecondOf(Assignment)]);
   end;
   else begin
    for Index:=0 to 3 do begin
     Costs[Index]:=AnalyzeSubframe(fSignals[Index],aCount,BitsOf(Index),fStereoSubframes[Index],fStereoResiduals[Index]);
    end;
    Best:=Costs[0]+Costs[1];
    Assignment:=FLACChannelIndependent+1;
    Cost:=Costs[0]+Costs[2];
    if Cost<Best then begin
     Best:=Cost;
     Assignment:=FLACChannelLeftSide;
    end;
    Cost:=Costs[2]+Costs[1];
    if Cost<Best then begin
     Best:=Cost;
     Assignment:=FLACChannelSideRight;
    end;
    Cost:=Costs[3]+Costs[2];
    if Cost<Best then begin
     Assignment:=FLACChannelMidSide;
    end;
   end;
  end;
 end else begin
  for Channel:=0 to fChannels-1 do begin
   AnalyzeSubframe(fBlock[Channel],aCount,fBits,fSubframes[Channel],fResiduals[Channel]);
  end;
 end;

 // The header: the code of the sync with a fixed size of the blocks, the size of this one, the rate, the channels, the
 // bits, the number of the frame, what the codes leave to be told behind, its check sum
 PutBits($fff8,16);
 if aCount=fBlockSize then begin
  case fBlockSize of
   1152:begin
    BlockSizeCode:=3;
   end;
   4096:begin
    BlockSizeCode:=12;
   end;
   else begin
    BlockSizeCode:=7;
   end;
  end;
 end else if aCount<=256 then begin
  BlockSizeCode:=6;
 end else begin
  BlockSizeCode:=7;
 end;
 case fSampleRate of
  88200:begin
   RateCode:=1;
  end;
  176400:begin
   RateCode:=2;
  end;
  192000:begin
   RateCode:=3;
  end;
  8000:begin
   RateCode:=4;
  end;
  16000:begin
   RateCode:=5;
  end;
  22050:begin
   RateCode:=6;
  end;
  24000:begin
   RateCode:=7;
  end;
  32000:begin
   RateCode:=8;
  end;
  44100:begin
   RateCode:=9;
  end;
  48000:begin
   RateCode:=10;
  end;
  96000:begin
   RateCode:=11;
  end;
  else begin
   RateCode:=0;
  end;
 end;
 case fBits of
  8:begin
   SizeCode:=1;
  end;
  12:begin
   SizeCode:=2;
  end;
  16:begin
   SizeCode:=4;
  end;
  20:begin
   SizeCode:=5;
  end;
  24:begin
   SizeCode:=6;
  end;
  32:begin
   SizeCode:=7;
  end;
  else begin
   SizeCode:=0;
  end;
 end;
 PutBits(BlockSizeCode,4);
 PutBits(RateCode,4);
 PutBits(Assignment,4);
 PutBits(SizeCode,3);
 PutBits(0,1);
 PutCodedNumber(fFrameNumber);
 case BlockSizeCode of
  6:begin
   PutBits(aCount-1,8);
  end;
  7:begin
   PutBits(aCount-1,16);
  end;
  else begin
  end;
 end;
 HeaderEnd:=fByteCount;
 CRC8:=0;
 for Index:=0 to HeaderEnd-1 do begin
  CRC8:=FLACCRC8Table[CRC8 xor fBytes[Index]];
 end;
 PutBits(CRC8,8);

 // The subframes
 if fChannels=2 then begin
  WriteSubframe(fSignals[FirstOf(Assignment)],aCount,fStereoSubframes[FirstOf(Assignment)],fStereoResiduals[FirstOf(Assignment)]);
  WriteSubframe(fSignals[SecondOf(Assignment)],aCount,fStereoSubframes[SecondOf(Assignment)],fStereoResiduals[SecondOf(Assignment)]);
 end else begin
  for Channel:=0 to fChannels-1 do begin
   WriteSubframe(fBlock[Channel],aCount,fSubframes[Channel],fResiduals[Channel]);
  end;
 end;

 // The footer
 AlignToByte;
 CRC16:=0;
 for Index:=0 to fByteCount-1 do begin
  CRC16:=TPasLLMUInt16((CRC16 shl 8) xor FLACCRC16Table[(CRC16 shr 8) xor fBytes[Index]]);
 end;
 PutBits(CRC16,16);

 // Out, its place and size kept
 if fCountFrames>=length(fFrameOffsets) then begin
  SetLength(fFrameOffsets,(fCountFrames*2)+16);
  SetLength(fFrameSampleCounts,(fCountFrames*2)+16);
 end;
 fFrameOffsets[fCountFrames]:=fOutputSize-fFirstFramePosition;
 fFrameSampleCounts[fCountFrames]:=aCount;
 inc(fCountFrames);
 Append(@fBytes[0],fByteCount);
 FrameSize:=fByteCount;
 if (fMinimumFrameSize<0) or (FrameSize<fMinimumFrameSize) then begin
  fMinimumFrameSize:=FrameSize;
 end;
 if FrameSize>fMaximumFrameSize then begin
  fMaximumFrameSize:=FrameSize;
 end;
 inc(fFrameNumber);
 fByteCount:=0;
 fAccumulator:=0;
 fAccumulatorBits:=0;
end;

procedure TPasLLMFLACEncoder.Write(const aSamples:PPasLLMInt32;const aFrames:TPasLLMInt32);
var Frame,Channel,ByteIndex,BytesPerSample,Taken,Count:TPasLLMInt32;
    Value:TPasLLMInt32;
    Source:PPasLLMInt32;
begin
 if fFinished or (aFrames<=0) then begin
  exit;
 end;

 // The MD5 of the samples as they are, little endian in whole bytes
 BytesPerSample:=(fBits+7) shr 3;
 Count:=(aFrames*fChannels)*BytesPerSample;
 if length(fMD5Bytes)<Count then begin
  SetLength(fMD5Bytes,Count);
 end;
 Source:=aSamples;
 ByteIndex:=0;
 for Frame:=0 to (aFrames*fChannels)-1 do begin
  Value:=Source^;
  inc(Source);
  fMD5Bytes[ByteIndex]:=TPasLLMUInt8(Value and $ff);
  if BytesPerSample>1 then begin
   fMD5Bytes[ByteIndex+1]:=TPasLLMUInt8((Value shr 8) and $ff);
  end;
  if BytesPerSample>2 then begin
   fMD5Bytes[ByteIndex+2]:=TPasLLMUInt8((Value shr 16) and $ff);
  end;
  if BytesPerSample>3 then begin
   fMD5Bytes[ByteIndex+3]:=TPasLLMUInt8((Value shr 24) and $ff);
  end;
  inc(ByteIndex,BytesPerSample);
 end;
 fMD5.Update(@fMD5Bytes[0],Count);

 // Into the blocks, each written as it is full
 Source:=aSamples;
 Taken:=0;
 while Taken<aFrames do begin
  Count:=aFrames-Taken;
  if Count>(fBlockSize-fBlockFill) then begin
   Count:=fBlockSize-fBlockFill;
  end;
  for Frame:=0 to Count-1 do begin
   for Channel:=0 to fChannels-1 do begin
    fBlock[Channel][fBlockFill+Frame]:=Source^;
    inc(Source);
   end;
  end;
  inc(fBlockFill,Count);
  inc(Taken,Count);
  if fBlockFill=fBlockSize then begin
   EncodeFrame(fBlockSize);
   fBlockFill:=0;
  end;
 end;
 inc(fTotalFrames,aFrames);
end;

procedure TPasLLMFLACEncoder.Finish;
begin
 if fFinished then begin
  exit;
 end;
 if fBlockFill>0 then begin
  EncodeFrame(fBlockFill);
  fBlockFill:=0;
 end;
 fFinished:=true;

 // STREAMINFO and the seek table again, now that the sizes, the count and the MD5 are known
 fByteCount:=0;
 fAccumulator:=0;
 fAccumulatorBits:=0;
 WriteStreamInfo;
 Patch(4,@fBytes[0],fByteCount);
 if fCountSeekPoints>0 then begin
  fByteCount:=0;
  WriteSeekTable;
  Patch(fSeekTablePosition,@fBytes[0],fByteCount);
 end;
 fByteCount:=0;
end;

function TPasLLMFLACEncoder.Output:TPasLLMUInt8DynamicArray;
begin
 result:=copy(fOutput,0,fOutputSize);
end;

function PasLLMDecodeFLAC(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;out aBitsPerSample:TPasLLMInt32):boolean;
var Decoder:TPasLLMFLACDecoder;
begin
 result:=false;
 aAudio.SampleRate:=0;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 aBitsPerSample:=0;
 try
  Decoder:=TPasLLMFLACDecoder.Create;
  try
   if Decoder.Decode(aData,aSize,false) then begin
    aAudio:=Decoder.fAudio;
    aBitsPerSample:=Decoder.fBitsPerSample;
    result:=true;
   end;
  finally
   FreeAndNil(Decoder);
  end;
 except
  aAudio.SampleRate:=0;
  aAudio.Channels:=0;
  aAudio.Frames:=0;
  aAudio.Samples:=nil;
  aBitsPerSample:=0;
  result:=false;
 end;
end;

function PasLLMEncodeFLAC(const aAudio:TPasLLMAudioSamples;const aBitsPerSample:TPasLLMInt32;const aTags:TPasLLMAudioTags;out aData:TPasLLMUInt8DynamicArray;
                          const aLevel:TPasLLMInt32):boolean;
const ChunkFrames=4096;
var Encoder:TPasLLMFLACEncoder;
    Buffer:TPasLLMInt32DynamicArray;
    Position:TPasLLMSizeInt;
    Count,Frame,Channel:TPasLLMInt32;
    Sample:TPasLLMFloat;
    Scale,Value:TPasLLMDouble;
    Maximum,Minimum:TPasLLMInt64;
begin
 result:=false;
 aData:=nil;
 if (aBitsPerSample<4) or (aBitsPerSample>32) or (aAudio.Channels<1) or (aAudio.Channels>FLACMaximumChannels) or
    (aAudio.SampleRate<1) or (aAudio.SampleRate>1048575) then begin
  exit;
 end;
 try
  aAudio.Validate;
  Encoder:=TPasLLMFLACEncoder.Create(aAudio.SampleRate,aAudio.Channels,aBitsPerSample,aAudio.Frames,aLevel,aTags);
  try

   // The floats as integers of the bits, in chunks of interleaved frames
   Buffer:=nil;
   SetLength(Buffer,ChunkFrames*aAudio.Channels);
   Maximum:=(TPasLLMInt64(1) shl (aBitsPerSample-1))-1;
   Minimum:=(-Maximum)-1;
   Scale:=TPasLLMDouble(TPasLLMInt64(1) shl (aBitsPerSample-1));
   Position:=0;
   while Position<aAudio.Frames do begin
    if (aAudio.Frames-Position)<ChunkFrames then begin
     Count:=TPasLLMInt32(aAudio.Frames-Position);
    end else begin
     Count:=ChunkFrames;
    end;
    for Channel:=0 to aAudio.Channels-1 do begin
     for Frame:=0 to Count-1 do begin
      Sample:=aAudio.Samples[((Channel*aAudio.Frames)+Position)+Frame];
      if IsNan(Sample) then begin
       Buffer[(Frame*aAudio.Channels)+Channel]:=0;
      end else begin
       Value:=Sample*Scale;
       if Value>=Maximum then begin
        Buffer[(Frame*aAudio.Channels)+Channel]:=TPasLLMInt32(Maximum);
       end else if Value<=Minimum then begin
        Buffer[(Frame*aAudio.Channels)+Channel]:=TPasLLMInt32(Minimum);
       end else begin
        Buffer[(Frame*aAudio.Channels)+Channel]:=TPasLLMInt32(round(Value));
       end;
      end;
     end;
    end;
    Encoder.Write(@Buffer[0],Count);
    inc(Position,Count);
   end;

   Encoder.Finish;
   aData:=Encoder.Output;
   result:=true;
  finally
   FreeAndNil(Encoder);
  end;
 except
  aData:=nil;
  result:=false;
 end;
end;

initialization
 InitializeFLACCRCTables;
end.
