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
unit PasLLM.Audio.MP3Encoder;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// A writer of MP3: Layer III of MPEG audio (ISO/IEC 11172-3), with the lower sampling frequencies of ISO/IEC 13818-3
// and the halves of these once more (MPEG-2.5), from samples as Double, one or two channels.
//
// The stream begins with a tag of ID3 version 2.4 where any of the tags is given, then a frame which holds no sound
// but the Info tag (Xing for VBR): the count of the frames and of the bytes, a table of 100 places to seek to, and
// behind it the extension which players read for gapless playback (the LAME tag), with the delay of the encoder and
// the padding behind the last sample in 12 bits each. Finish writes both once more with what is known then.
//
// A frame of MPEG-1 holds two granules of 576 samples, one of MPEG-2 and 2.5 holds one. A frame is its header, its
// side information (how each granule and channel is coded) and its share of the main data. The main data of a frame
// may begin up to 511 bytes (255 in MPEG-2) before the frame, in what the frames before it left unused: the bit
// reservoir.
//
// The way of the samples:
//
// - At a rate MPEG cannot carry, the samples are resampled to the nearest one it can, through a sinc in a Kaiser
//   window and without delay.
// - The polyphase analysis filterbank of the standard (the window of 512 taps, 11172-3 C.1.3) splits each channel
//   into 32 subbands. Each subband goes through an MDCT of 36 samples, or three of 12 in a short block, over the 18
//   samples of the granule and the 18 before, in the window of the type of the block: normal, start, short or stop.
//   The butterflies of the alias reduction finish a long block; a short block is brought into the order of its
//   coding, band by band, the three windows of a band after each other.
// - The psychoacoustic models, of 1024 samples centered on the long window of a granule (with their limit against
//   pre-echoes) and of 256 on each short window, give the ratio of the masking threshold to the energy in each
//   scalefactor band; that ratio times the energy of the band in the MDCT is the noise the band may carry, but no
//   more than a least distance below that energy (more at the low frequencies) and than twice the threshold of the
//   model itself, and at least the threshold in quiet (where a sine of full scale stands at 96 dB), on every line of
//   a band the lowest the model holds within it.
// - A granule takes short blocks where the high-passed input jumps in energy, which is known a granule ahead, so
//   that the granule before can take a start block.
// - Two channels are coded frame by frame as left and right, or as mid and side where the estimate of the
//   perceptual entropy says that takes fewer bits; mid and side may carry the lower of the noises left and right may
//   carry.
// - Quantization: each band takes the coarsest quarter step at which its noise stays within what it may carry, all
//   of these shifted by an offset common to the frame; a band whose energy lies within it is left silent. The global
//   gain is the coarsest of the steps, and the scalefactors, with scalefac_scale, preflag and in short blocks the
//   gain of each window, bring every band down to its own. The offset is searched so that the frame fits its bits:
//   with CBR its payload, saving into the reservoir on easy frames and spending from it on hard ones; with VBR the
//   offset follows from the quality, and each frame takes the lowest bit rate that carries it.
// - Huffman coding: the big values in up to three regions, each with the table that codes it in the fewest bits,
//   the split into the regions found by trying each; the quadruples of -1, 0 and 1 above them with table A or B,
//   whichever is shorter. In MPEG-1 the second granule takes over the scalefactors of the first where they are the
//   same (scfsi).
//
// The analysis and the MDCT delay the sound by 528 samples, which with the 529 of a decoder (its synthesis
// filterbank and one more by convention) make 1057. The extension tells that delay and the padding behind the last
// sample, so that a decoder gives exactly the samples written, no more and no fewer.

interface

uses SysUtils,
     Classes,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Psychoacoustics;

type TPasLLMAudioMP3EncoderMode=
      (
       CBR,
       VBR
      );

     TPasLLMAudioMP3EncoderBitRates=array of TPasLLMInt32;

     TPasLLMAudioMP3EncoderBytes=TPasLLMUInt8DynamicArray;

     TPasLLMAudioMP3EncoderValues=array of TPasLLMDouble;

     TPasLLMAudioMP3EncoderOffsets=array of TPasLLMInt64;

     TPasLLMAudioMP3EncoderChannelValues=array[0..1] of TPasLLMAudioMP3EncoderValues;

     { TPasLLMAudioMP3EncoderResampler }

     // Samples from one rate to another through a sinc in a Kaiser window: output sample n is taken at the input
     // position n*input rate/output rate itself, so there is no delay. Going down, the sinc is widened to the lower
     // rate, against aliasing
     TPasLLMAudioMP3EncoderResampler=class
      public
       const KernelSteps=256;
             Beta:TPasLLMDouble=8.6;
             Width=24.0;
             MaximumPhases=4096;
             MaximumWeights=1 shl 20;
      private
       fInputRate:TPasLLMInt32;
       fOutputRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fHalfWidth:TPasLLMInt32;
       fCutoff:TPasLLMDouble;
       // The kernel from the middle outwards, KernelSteps values per input sample
       fKernel:TPasLLMAudioMP3EncoderValues;
       // The greatest common divisor of the rates, and where the phases of the outputs between the inputs are no
       // more than MaximumPhases (and their weights no more than MaximumWeights) the weights of the taps of each,
       // 2*fHalfWidth of them
       fDivisor:TPasLLMInt32;
       fPhaseWeights:TPasLLMAudioMP3EncoderValues;
       // The input still needed, per channel, from input sample fHistoryStart on
       fHistory:TPasLLMAudioMP3EncoderChannelValues;
       fHistoryStart:TPasLLMInt64;
       fHistoryCount:TPasLLMInt32;
       fInputCount:TPasLLMInt64;
       fOutputCount:TPasLLMInt64;
       function Weight(const aDistance:TPasLLMDouble):TPasLLMDouble;
       procedure Append(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
       function Produce(const aLimit:TPasLLMInt64;const aComplete:boolean;var aOutput:TPasLLMAudioMP3EncoderValues):TPasLLMInt32;
      public
       constructor Create(const aInputRate,aOutputRate,aChannels:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // aFrames frames of interleaved samples in; as many frames out into aOutput as the input reaches, their count
       function Process(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32;var aOutput:TPasLLMAudioMP3EncoderValues):TPasLLMInt32;
       // The frames still due after the end of the input, which is taken as silent beyond it: up to the count of
       // the input converted to the output rate
       function Flush(var aOutput:TPasLLMAudioMP3EncoderValues):TPasLLMInt32;
     end;

     // The 576 lines of a granule
     TPasLLMAudioMP3EncoderSpectrum=array[0..575] of TPasLLMDouble;

     TPasLLMAudioMP3EncoderQuantized=array[0..575] of TPasLLMInt32;
     PPasLLMAudioMP3EncoderQuantized=^TPasLLMAudioMP3EncoderQuantized;

     // A value per band entry: the 22 bands of a long block, or the 13 bands of a short block three times, once per
     // window, in the order of the coding (entry = 3*band+window)
     TPasLLMAudioMP3EncoderBandValues=array[0..38] of TPasLLMDouble;

     TPasLLMAudioMP3EncoderBandIntegers=array[0..38] of TPasLLMInt32;

     TPasLLMAudioMP3EncoderBandFlags=array[0..38] of boolean;

     TPasLLMAudioMP3EncoderBandEdges=array[0..39] of TPasLLMInt32;

     // The noise of each entry at each quarter step from its finest on, as far as the searches of a frame have
     // needed it, -1 where not yet
     TPasLLMAudioMP3EncoderNoiseCache=array[0..38,0..79] of TPasLLMDouble;

     TPasLLMAudioMP3EncoderLongEdges=array[0..22] of TPasLLMInt32;

     TPasLLMAudioMP3EncoderShortEdges=array[0..13] of TPasLLMInt32;

     TPasLLMAudioMP3EncoderWindowGains=array[0..2] of TPasLLMInt32;

     TPasLLMAudioMP3EncoderTableSelects=array[0..2] of TPasLLMInt32;

     TPasLLMAudioMP3EncoderLengths=array[0..3] of TPasLLMInt32;

     // 18 slots of 32 subband samples: one granule of one channel
     TPasLLMAudioMP3EncoderSubbandSamples=array[0..17,0..31] of TPasLLMDouble;
     PPasLLMAudioMP3EncoderSubbandSamples=^TPasLLMAudioMP3EncoderSubbandSamples;

     TPasLLMAudioMP3EncoderSubbandHistory=array[0..2] of TPasLLMAudioMP3EncoderSubbandSamples;

     TPasLLMAudioMP3EncoderChannelSubbands=array[0..1] of TPasLLMAudioMP3EncoderSubbandHistory;

     // Three granules of input of one channel, the newest last
     TPasLLMAudioMP3EncoderInput=array[0..1727] of TPasLLMDouble;
     PPasLLMAudioMP3EncoderInput=^TPasLLMAudioMP3EncoderInput;

     TPasLLMAudioMP3EncoderChannelInputs=array[0..1] of TPasLLMAudioMP3EncoderInput;

     TPasLLMAudioMP3EncoderModels=array[0..1] of TPasLLMAudioPsychoacoustics;

     // The energies of the high-passed input in blocks of 64 samples, and where they jump, as rings
     TPasLLMAudioMP3EncoderAttackEnergies=array[0..63] of TPasLLMDouble;

     TPasLLMAudioMP3EncoderAttackFlags=array[0..63] of boolean;

     TPasLLMAudioMP3EncoderChannelAttackEnergies=array[0..1] of TPasLLMAudioMP3EncoderAttackEnergies;

     TPasLLMAudioMP3EncoderChannelAttackFlags=array[0..1] of TPasLLMAudioMP3EncoderAttackFlags;

     TPasLLMAudioMP3EncoderChannelIntegers=array[0..1] of TPasLLMInt32;

     // What the psychoacoustic models say of one granule of one channel: the ratio of the masking threshold to the
     // energy in each long band and in each short band of each window, and the threshold itself in the scale of the
     // MDCT; and whether its long window holds an attack
     TPasLLMAudioMP3EncoderAnalysis=record
      LongRatio:TPasLLMAudioMP3EncoderBandValues;
      ShortRatio:TPasLLMAudioMP3EncoderBandValues;
      LongThreshold:TPasLLMAudioMP3EncoderBandValues;
      ShortThreshold:TPasLLMAudioMP3EncoderBandValues;
      Attack:boolean;
     end;
     PPasLLMAudioMP3EncoderAnalysis=^TPasLLMAudioMP3EncoderAnalysis;

     TPasLLMAudioMP3EncoderChannelAnalyses=array[0..1] of TPasLLMAudioMP3EncoderAnalysis;

     TPasLLMAudioMP3EncoderAnalyses=array[0..2] of TPasLLMAudioMP3EncoderChannelAnalyses;

     TPasLLMAudioMP3EncoderGranuleFlags=array[0..2] of boolean;

     TPasLLMAudioMP3EncoderGranuleTypes=array[0..2] of TPasLLMInt32;

     // One granule of one channel on its way through quantization and coding
     TPasLLMAudioMP3EncoderGranule=record
      // The spectrum in the order of the coding, its magnitudes, and these to the power of 3/4
      Spectrum:TPasLLMAudioMP3EncoderSpectrum;
      Magnitude:TPasLLMAudioMP3EncoderSpectrum;
      Magnitude34:TPasLLMAudioMP3EncoderSpectrum;
      // 0 normal, 1 start, 2 short, 3 stop; its band entries and their edges in lines
      BlockType:TPasLLMInt32;
      Entries:TPasLLMInt32;
      Edges:TPasLLMAudioMP3EncoderBandEdges;
      // Per entry: the energy, the noise it may carry, the largest magnitude to the power of 3/4, the sum of the
      // square roots of the magnitudes, the finest quarter step that keeps every value within 8206 and the coarsest
      // that leaves it silent
      Energy:TPasLLMAudioMP3EncoderBandValues;
      Allowed:TPasLLMAudioMP3EncoderBandValues;
      Peak34:TPasLLMAudioMP3EncoderBandValues;
      RootSum:TPasLLMAudioMP3EncoderBandValues;
      Lowest:TPasLLMAudioMP3EncoderBandIntegers;
      Highest:TPasLLMAudioMP3EncoderBandIntegers;
      // Per entry for the offset of the last search: whether it is left silent, the coarsest quarter step that
      // keeps its noise within the target (and that of the search before, to start from), and the step it is
      // quantized with
      Silent:TPasLLMAudioMP3EncoderBandFlags;
      Target:TPasLLMAudioMP3EncoderBandIntegers;
      Previous:TPasLLMAudioMP3EncoderBandIntegers;
      Exponents:TPasLLMAudioMP3EncoderBandIntegers;
      // How it is coded
      Quantized:TPasLLMAudioMP3EncoderQuantized;
      GlobalGain:TPasLLMInt32;
      ScalefacScale:TPasLLMInt32;
      Preflag:boolean;
      SubblockGain:TPasLLMAudioMP3EncoderWindowGains;
      Scalefactors:TPasLLMAudioMP3EncoderBandIntegers;
      ScalefacCompress:TPasLLMInt32;
      // MPEG-2: which of the three ranges of scalefac_compress, and the lengths of the four partitions; MPEG-1:
      // slen1 and slen2 in the first two
      ScalefacRow:TPasLLMInt32;
      Lengths:TPasLLMAudioMP3EncoderLengths;
      Part2Bits:TPasLLMInt32;
      Part3Bits:TPasLLMInt32;
      // The big values in pairs, the end of the quadruples in lines, the tables and the regions
      BigValues:TPasLLMInt32;
      Count1End:TPasLLMInt32;
      TableSelect:TPasLLMAudioMP3EncoderTableSelects;
      Region0Count:TPasLLMInt32;
      Region1Count:TPasLLMInt32;
      Count1Table:TPasLLMInt32;
      // The least offset at which its bits fit into part2_3_length
      MinimumOffset:TPasLLMDouble;
      NoiseCache:TPasLLMAudioMP3EncoderNoiseCache;
     end;
     PPasLLMAudioMP3EncoderGranule=^TPasLLMAudioMP3EncoderGranule;

     TPasLLMAudioMP3EncoderChannelGranules=array[0..1] of TPasLLMAudioMP3EncoderGranule;

     TPasLLMAudioMP3EncoderFrameGranules=array[0..1] of TPasLLMAudioMP3EncoderChannelGranules;

     // The header and the side information of a frame
     TPasLLMAudioMP3EncoderHead=array[0..35] of TPasLLMUInt8;

     // A frame waiting for the main data that fills its payload: the main data of the frames as one stream, its
     // payload from PayloadStart on in that stream
     TPasLLMAudioMP3EncoderPendingFrame=record
      Head:TPasLLMAudioMP3EncoderHead;
      HeadBytes:TPasLLMInt32;
      PayloadBytes:TPasLLMInt32;
      PayloadStart:TPasLLMInt64;
     end;
     PPasLLMAudioMP3EncoderPendingFrame=^TPasLLMAudioMP3EncoderPendingFrame;

     TPasLLMAudioMP3EncoderPendingFrames=array[0..15] of TPasLLMAudioMP3EncoderPendingFrame;

     { TPasLLMAudioMP3EncoderBitWriter }

     // Bits into bytes, the highest first
     TPasLLMAudioMP3EncoderBitWriter=record
      public
       Bytes:TPasLLMAudioMP3EncoderBytes;
       Count:TPasLLMInt32;
       Accumulator:TPasLLMUInt64;
       AccumulatorBits:TPasLLMInt32;
       procedure Clear;
       procedure PutBits(const aValue:TPasLLMUInt32;const aCount:TPasLLMInt32);
       // Zeros up to the next whole byte
       procedure Align;
       function BitCount:TPasLLMInt64;
     end;
     PPasLLMAudioMP3EncoderBitWriter=^TPasLLMAudioMP3EncoderBitWriter;

     { TPasLLMAudioMP3Encoder }

     TPasLLMAudioMP3Encoder=class
      public
       const MinimumQuality=0;
             MaximumQuality=9;
             DefaultQuality=2;
             DefaultBitRate=192;
             // The delay of the analysis and the MDCT, which the extension of the Info tag tells
             EncoderDelay=528;
             // The short version string of the extension: players trust its delay and padding only behind the name
             // of the encoder which brought the extension in, followed by a version of it that has its fields as
             // they are written here
             ExtensionVersion='LAME3.100';
      private
       fStream:TStream;
       fStreamStart:TPasLLMInt64;
       fInfoPosition:TPasLLMInt64;
       fInfoBytes:TPasLLMInt32;
       fInfoBitRateIndex:TPasLLMInt32;
       fTagBytes:TPasLLMInt32;
       fTags:TPasLLMAudioTags;
       fInputSampleRate:TPasLLMInt32;
       fSampleRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fMode:TPasLLMAudioMP3EncoderMode;
       fBitRate:TPasLLMInt32;
       fBitRateIndex:TPasLLMInt32;
       fQuality:TPasLLMInt32;
       fQualityOffset:TPasLLMDouble;
       // The format at the rate: its number (0 to 8: MPEG-2.5 at 11.025, 12 and 8 kHz, MPEG-2 at 22.05, 24 and 16
       // kHz, MPEG-1 at 44.1, 48 and 32 kHz), MPEG-1 or not, the granules of a frame, the bytes of the side
       // information
       fRateNumber:TPasLLMInt32;
       fMPEG1:boolean;
       fGranules:TPasLLMInt32;
       fSideInfoBytes:TPasLLMInt32;
       // The bands at the rate: their edges in lines, those of the short bands in the order of the coding, the
       // threshold in quiet of each entry, where region 1 begins in blocks with window switching
       fLongEdges:TPasLLMAudioMP3EncoderLongEdges;
       fShortEdges:TPasLLMAudioMP3EncoderShortEdges;
       fShortCodedEdges:TPasLLMAudioMP3EncoderBandEdges;
       fLongQuiet:TPasLLMAudioMP3EncoderBandValues;
       fShortQuiet:TPasLLMAudioMP3EncoderBandValues;
       fShortRegion1:TPasLLMInt32;
       fSwitchRegion1:TPasLLMInt32;
       // The lines of the long and of the short model within each band, and the factor that takes the sum of a band
       // over these lines into the scale of the MDCT
       fLongFromLines:TPasLLMAudioMP3EncoderBandIntegers;
       fLongToLines:TPasLLMAudioMP3EncoderBandIntegers;
       fShortFromLines:TPasLLMAudioMP3EncoderBandIntegers;
       fShortToLines:TPasLLMAudioMP3EncoderBandIntegers;
       fLongScales:TPasLLMAudioMP3EncoderBandValues;
       fShortScales:TPasLLMAudioMP3EncoderBandValues;
       // The least distance of the noise below the energy of each entry, as a ratio of energies
       fLongMinimumRatio:TPasLLMAudioMP3EncoderBandValues;
       fShortMinimumRatio:TPasLLMAudioMP3EncoderBandValues;
       // The lowpass: its frequency, and the gain of each line of a long and of a short block in the order of the
       // coding
       fLowpassFrequency:TPasLLMDouble;
       fLongLowpass:TPasLLMAudioMP3EncoderSpectrum;
       fShortLowpass:TPasLLMAudioMP3EncoderSpectrum;
       // The input: resampled where it must be, gathered granule by granule; the subband samples of the last three
       // granules; the models of 1024 and of 256 samples of each channel, what they said of the last three granules;
       // the attacks
       fResampler:TPasLLMAudioMP3EncoderResampler;
       fResampled:TPasLLMAudioMP3EncoderValues;
       fInput:TPasLLMAudioMP3EncoderChannelInputs;
       fInputFill:TPasLLMInt32;
       fInputFrames:TPasLLMInt64;
       fSubbands:TPasLLMAudioMP3EncoderChannelSubbands;
       fLongModels:TPasLLMAudioMP3EncoderModels;
       fShortModels:TPasLLMAudioMP3EncoderModels;
       fAnalyses:TPasLLMAudioMP3EncoderAnalyses;
       fAttackEnergies:TPasLLMAudioMP3EncoderChannelAttackEnergies;
       fAttackFlags:TPasLLMAudioMP3EncoderChannelAttackFlags;
       fWantShort:TPasLLMAudioMP3EncoderGranuleFlags;
       fBlockTypes:TPasLLMAudioMP3EncoderGranuleTypes;
       fArrived:TPasLLMInt64;
       // The granules of the frame being gathered, its coding of the channels, its scfsi
       fFrame:TPasLLMAudioMP3EncoderFrameGranules;
       fMidSide:boolean;
       fSCFSI:TPasLLMAudioMP3EncoderChannelIntegers;
       // The reservoir in bytes, the most it may hold, the remainder that sets the padding of CBR, how hard the
       // frames were for their bits on average
       fReservoir:TPasLLMInt32;
       fReservoirMaximum:TPasLLMInt32;
       fPaddingRemainder:TPasLLMInt64;
       fHardness:TPasLLMDouble;
       // The offset the frame before was coded with, where the search of the next starts
       fOffset:TPasLLMDouble;
       // The main data of the frames as one stream from fMainDataBase on up to fMainDataEnd, the end of the payloads
       // of the frames so far, and the frames waiting for their payload
       fMainWriter:TPasLLMAudioMP3EncoderBitWriter;
       fSideWriter:TPasLLMAudioMP3EncoderBitWriter;
       fMainData:TPasLLMAudioMP3EncoderBytes;
       fMainDataBase:TPasLLMInt64;
       fMainDataEnd:TPasLLMInt64;
       fPayloadEnd:TPasLLMInt64;
       fPending:TPasLLMAudioMP3EncoderPendingFrames;
       fPendingCount:TPasLLMInt32;
       fFrameBuffer:TPasLLMAudioMP3EncoderBytes;
       // What the Info tag tells: the frames, their bytes and places, the check sum over them, the lowest bit rate
       // taken
       fFrameCount:TPasLLMInt64;
       fAudioBytes:TPasLLMInt64;
       fFrameOffsets:TPasLLMAudioMP3EncoderOffsets;
       fMusicCRC:TPasLLMUInt16;
       fLowestBitRate:TPasLLMInt32;
       fFinished:boolean;
       function BitRateOfIndex(const aIndex:TPasLLMInt32):TPasLLMInt32;
       function FrameBytesOf(const aIndex:TPasLLMInt32;const aPadding:boolean):TPasLLMInt32;
       procedure SetupBands;
       procedure SetupLowpass;
       function BuildTag(const aFinal:boolean):TPasLLMAudioMP3EncoderBytes;
       procedure WriteInfoFrame;
       procedure Feed(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32;const aSilent:boolean);
       procedure AnalyzeSubbands(const aChannel,aSlot:TPasLLMInt32);
       procedure AnalyzeModels(const aChannel,aSlot:TPasLLMInt32);
       procedure AnalyzeShort(const aChannel,aSlot:TPasLLMInt32);
       function DetectAttack(const aChannel:TPasLLMInt32):boolean;
       procedure Transform(const aChannel,aBlockType:TPasLLMInt32;var aGranule:TPasLLMAudioMP3EncoderGranule);
       procedure PrepareGranule(const aAnalysis:TPasLLMAudioMP3EncoderAnalysis;var aGranule:TPasLLMAudioMP3EncoderGranule);
       procedure GranuleArrived;
       procedure ChooseStereo;
       procedure PrepareQuantization(var aGranule:TPasLLMAudioMP3EncoderGranule);
       function BandNoise(var aGranule:TPasLLMAudioMP3EncoderGranule;const aEntry,aExponent:TPasLLMInt32):TPasLLMDouble;
       function TargetExponent(var aGranule:TPasLLMAudioMP3EncoderGranule;const aEntry:TPasLLMInt32;const aTarget:TPasLLMDouble):TPasLLMInt32;
       procedure FitLong(var aGranule:TPasLLMAudioMP3EncoderGranule);
       procedure FitShort(var aGranule:TPasLLMAudioMP3EncoderGranule);
       procedure QuantizeEntries(var aGranule:TPasLLMAudioMP3EncoderGranule);
       function ScalefactorBits(var aGranule:TPasLLMAudioMP3EncoderGranule;const aSCFSI:TPasLLMInt32):TPasLLMInt32;
       function BestTable(const aGranule:TPasLLMAudioMP3EncoderGranule;const aFrom,aTo:TPasLLMInt32;out aBits:TPasLLMInt32):TPasLLMInt32;
       function OptimizeRegions(var aGranule:TPasLLMAudioMP3EncoderGranule):TPasLLMInt32;
       function HuffmanBits(var aGranule:TPasLLMAudioMP3EncoderGranule;const aSearch:boolean):TPasLLMInt32;
       function QuantizeGranule(var aGranule:TPasLLMAudioMP3EncoderGranule;const aOffset:TPasLLMDouble):TPasLLMInt32;
       function FrameBits(const aOffset:TPasLLMDouble):TPasLLMInt64;
       function FitOffset(const aTarget:TPasLLMInt64;const aStart:TPasLLMDouble;const aStartBits:TPasLLMInt64):TPasLLMDouble;
       procedure ShareScalefactors;
       procedure WriteScalefactors(const aGranule:TPasLLMAudioMP3EncoderGranule;const aGranuleIndex,aChannel:TPasLLMInt32);
       procedure WriteHuffman(const aGranule:TPasLLMAudioMP3EncoderGranule);
       procedure BuildHead(const aBitRateIndex:TPasLLMInt32;const aPadding:boolean;var aFrame:TPasLLMAudioMP3EncoderPendingFrame);
       procedure AppendMainData(const aData:PPasLLMUInt8;const aCount:TPasLLMInt32);
       procedure WriteFrame(const aFrame:TPasLLMAudioMP3EncoderPendingFrame);
       procedure FlushFrames(const aAll:boolean);
       procedure EncodeFrame;
      public
       // A stream of aSampleRate (any; where MPEG cannot carry it, resampled inside to the nearest rate it can) and
       // aChannels (1 or 2) written to aStream from its position on; aBitRate in kbit/s for CBR (the nearest legal
       // one taken), aQuality 0 (best) to 9 for VBR. aTags go into a tag of ID3v2.4
       constructor Create(const aStream:TStream;const aSampleRate,aChannels:TPasLLMInt32;const aMode:TPasLLMAudioMP3EncoderMode;
                          const aBitRate,aQuality:TPasLLMInt32;const aTags:TPasLLMAudioTags); reintroduce;
       destructor Destroy; override;
       // aFrames frames of interleaved samples, full scale at +-1.0
       procedure Write(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
       // The last frames, then the Info frame and the tag written again in place; the stream stands at its end
       procedure Finish;
       // The rate a stream of aSampleRate is written at
       class function OutputSampleRate(const aSampleRate:TPasLLMInt32):TPasLLMInt32; static;
       // The bit rates in kbit/s a stream of aOutputSampleRate may take
       class function BitRatesOf(const aOutputSampleRate:TPasLLMInt32):TPasLLMAudioMP3EncoderBitRates; static;
      public
       property SampleRate:TPasLLMInt32 read fSampleRate;
       property BitRate:TPasLLMInt32 read fBitRate;
       property LowpassFrequency:TPasLLMDouble read fLowpassFrequency;
       // The frames of samples written so far at the output rate, and the frames of MPEG written
       property InputFrames:TPasLLMInt64 read fInputFrames;
       property FrameCount:TPasLLMInt64 read fFrameCount;
     end;

// aAudio as an MP3 stream into aData. aBitRate above 0: CBR at the legal bit rate nearest to aBitRate kbit/s at the
// output rate; aBitRate 0 or below: VBR at the quality -aBitRate, 0 (the best, the largest) to 9 (the smallest),
// below -9 taken as 9. Any input rate (resampled inside to the nearest rate MPEG carries) and one or two channels;
// aTags go into a tag of ID3v2.4. False, with aData empty, for more than two channels, for audio that does not hold
// together, or where the encoder fails
function PasLLMEncodeMP3(const aAudio:TPasLLMAudioSamples;const aBitRate:TPasLLMInt32;const aTags:TPasLLMAudioTags;out aData:TPasLLMUInt8DynamicArray):boolean;

implementation

uses PasLLM.Audio.MPEG.Tables;

const MP3Lines=576;

      // The decoder delay by convention, and with the delay of the encoder the samples a decoder gives before the
      // first one written
      MP3DecoderDelay=529;
      MP3TotalDelay=TPasLLMAudioMP3Encoder.EncoderDelay+MP3DecoderDelay;

      // The quarter steps the tables reach, the largest value Huffman codes, the rounding of the quantizer
      // (somewhat below one half: a value just above a half more often to the smaller step, which saves more bits
      // than it adds noise, as the search of the steps makes up for it)
      MP3ExponentMinimum=-420;
      MP3ExponentMaximum=120;
      MP3LargestValue=8206;
      MP3Rounding:TPasLLMDouble=0.35;

      // The offsets in dB the search of a frame stays within: below the lowest the noise is far out of hearing, and
      // its steps would be finer than decoders reckon; at the highest every band is silent
      MP3OffsetLowest=-30.0;
      MP3OffsetHighest=100.0;

      // The most bits part2_3_length holds
      MP3Part23Limit=4095;

      // How many quarter steps the topmost band, which has no scalefactor, may stay coarser than it should
      MP3TopBandSlack=6;

      // How far the noise of a band may exceed the threshold of the model, where the transform holds more energy
      // than the model saw
      MP3ThresholdMargin=2.0;

      // The least distance in dB of the noise of a band below its energy, whatever the model says, as tuning of the
      // encoder: the model gives the threshold for steady noise, while that of the quantizer changes from granule to
      // granule and is heard sooner, most of all at the bottom, where the slow tones of music change too little
      // within a block to count as tonal. As much at the bottom up to MP3MaskingLowBark, falling evenly to the
      // middle at MP3MaskingMiddleBark and to the high at MP3MaskingHighBark; short blocks MP3MaskingShort less. Set
      // by the noise over the masking threshold measured on music, which it lowers at every rate
      MP3MaskingLow=24.0;
      MP3MaskingMiddle=18.0;
      MP3MaskingHigh=6.0;
      MP3MaskingLowBark=4.0;
      MP3MaskingMiddleBark=12.0;
      MP3MaskingHighBark=18.0;
      MP3MaskingShort=6.0;

      // The weight of a quarter step finer than needed, in bits per line, for the choice of the scalefactors; how
      // many steps below the coarsest the global gain is tried at
      MP3ExcessWeight:TPasLLMDouble=0.1;
      MP3GainSearch=6;

      // An attack: a block of 64 samples of the high-passed input with this many times the energy of the largest of
      // the eight before, and at least this energy
      MP3AttackRatio=10.0;
      MP3AttackFloor:TPasLLMDouble=1e-5;

      // A level in dB to a ratio of energies: 10^(dB*MP3DecibelScale)
      MP3DecibelScale:TPasLLMDouble=0.1;

      // The exponents of the quantizer: 4/3 of its power law, and 16/3 and 8/3 for the quarter steps of the estimates
      // of the searches
      MP3FourThirds:TPasLLMDouble=1.3333333333333333333;
      MP3SixteenThirds:TPasLLMDouble=5.3333333333333333333;
      MP3EightThirds:TPasLLMDouble=2.6666666666666666667;

      // The cutoff of the resampler as a share of the lower rate, where the series of the Bessel function stops, the
      // share a second channel adds to the bits per sample of the lowpass, the edges of the raised cosine of the
      // lowpass around its frequency, how much the hardness of the frames keeps of itself from frame to frame, and
      // the least distance the search of the offset keeps from its bounds and finishes within
      MP3ResamplerCutoff:TPasLLMDouble=0.47;
      MP3BesselPrecision:TPasLLMDouble=1e-17;
      MP3LowpassSecondChannel:TPasLLMDouble=0.6;
      MP3LowpassLow:TPasLLMDouble=0.96;
      MP3LowpassHigh:TPasLLMDouble=1.04;
      MP3HardnessKeep:TPasLLMDouble=0.9;
      MP3HardnessTake:TPasLLMDouble=0.1;
      MP3OffsetMargin:TPasLLMDouble=0.05;
      MP3OffsetPrecision:TPasLLMDouble=0.1;

      // 1/sqrt(2), for mid and side
      MP3OneOverSquareRoot2:TPasLLMDouble=0.70710678118654752440;

      MP3BitRatesMPEG1:array[1..14] of TPasLLMInt32=(32,40,48,56,64,80,96,112,128,160,192,224,256,320);
      MP3BitRatesMPEG2:array[1..14] of TPasLLMInt32=(8,16,24,32,40,48,56,64,80,96,112,128,144,160);

      // By the number of the rate
      MP3SampleRates:array[0..8] of TPasLLMInt32=(11025,12000,8000,22050,24000,16000,44100,48000,32000);

      // The offset of VBR by the quality, in dB of noise over the masking threshold
      MP3QualityOffsets:array[0..9] of TPasLLMDouble=(-11.0,-8.5,-6.0,-4.0,-2.0,0.0,2.0,4.0,6.5,9.0);

      // The lowpass of VBR by the quality, as a fraction of half the rate
      MP3QualityLowpass:array[0..9] of TPasLLMDouble=(0.95,0.92,0.89,0.86,0.83,0.80,0.76,0.72,0.66,0.60);

      // The lowpass of CBR by the bits per sample of a channel (a second one counted as 0.6), as a fraction of half
      // the rate
      MP3LowpassBits:array[0..10] of TPasLLMDouble=(0.25,0.4,0.6,0.8,1.0,1.2,1.5,1.8,2.2,2.6,3.2);
      MP3LowpassFractions:array[0..10] of TPasLLMDouble=(0.22,0.32,0.42,0.50,0.57,0.64,0.72,0.79,0.86,0.90,0.95);
      MP3LowpassHighest=20500.0;

      // The tables of the big values that may code a region whose largest value is 1 to 15; 16 and 24 stand for
      // their families with linbits (16 to 23 and 24 to 31), which also code 15 itself
      MP3CandidateCounts:array[1..15] of TPasLLMInt32=(3,4,5,6,6,5,5,4,4,4,4,4,4,4,4);
      MP3Candidates:array[1..15,0..5] of TPasLLMInt32=
       (
        (1,2,3,0,0,0),
        (2,3,5,6,0,0),
        (5,6,7,8,9,0),
        (7,8,9,10,11,12),
        (7,8,9,10,11,12),
        (10,11,12,13,15,0),
        (10,11,12,13,15,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0),
        (13,15,16,24,0,0)
       );

      // The tables without linbits, for the search of the regions
      MP3PlainTables:array[0..12] of TPasLLMInt32=(1,2,3,5,6,7,8,9,10,11,12,13,15);

      // MPEG-2: how many scalefactors each of the four partitions holds, by the range of scalefac_compress and by
      // long and short blocks, and the most bits each may take there
      MP3PartitionCounts:array[0..2,0..1,0..3] of TPasLLMInt32=
       (
        ((6,5,5,5),(9,9,9,9)),
        ((6,5,7,3),(9,9,12,6)),
        ((11,10,0,0),(18,18,0,0))
       );
      MP3PartitionLimits:array[0..2,0..3] of TPasLLMInt32=((4,4,3,3),(4,4,3,0),(3,2,0,0));

      // MPEG-1: the first band of each of the four groups of scfsi, and the band after the last
      MP3GroupFirst:array[0..4] of TPasLLMInt32=(0,6,11,16,21);

type TPasLLMAudioMP3HuffmanCodes=array[0..31,0..255] of TPasLLMUInt32;

     TPasLLMAudioMP3HuffmanLengths=array[0..31,0..255] of TPasLLMInt32;

     TPasLLMAudioMP3TableValues=array[0..31] of TPasLLMInt32;

     TPasLLMAudioMP3Count1Codes=array[0..1,0..15] of TPasLLMUInt32;

     TPasLLMAudioMP3Count1Lengths=array[0..1,0..15] of TPasLLMInt32;

     TPasLLMAudioMP3Power43=array[0..MP3LargestValue] of TPasLLMDouble;

     TPasLLMAudioMP3ExponentValues=array[MP3ExponentMinimum..MP3ExponentMaximum] of TPasLLMDouble;

     TPasLLMAudioMP3AnalysisWindow=array[0..511] of TPasLLMDouble;

     TPasLLMAudioMP3DCTValues=array[0..31] of TPasLLMDouble;
     PPasLLMAudioMP3DCTValues=^TPasLLMAudioMP3DCTValues;

     TPasLLMAudioMP3LongWindows=array[0..3,0..35] of TPasLLMDouble;

     TPasLLMAudioMP3ShortWindow=array[0..11] of TPasLLMDouble;

     TPasLLMAudioMP3Transform18=array[0..17,0..17] of TPasLLMDouble;

     TPasLLMAudioMP3Transform6=array[0..5,0..5] of TPasLLMDouble;

     TPasLLMAudioMP3AliasValues=array[0..7] of TPasLLMDouble;

     TPasLLMAudioMP3CRCTable=array[0..255] of TPasLLMUInt16;

var // Per table and pair x*16+y (both within 15): the code, its length, and its length with the signs
    HuffmanCodes:TPasLLMAudioMP3HuffmanCodes;
    HuffmanLengths:TPasLLMAudioMP3HuffmanLengths;
    HuffmanCosts:TPasLLMAudioMP3HuffmanLengths;
    // The largest value each table codes, and its linbits
    TableLargest:TPasLLMAudioMP3TableValues;
    TableLinbits:TPasLLMAudioMP3TableValues;
    // The quadruples of count1 by v*8+w*4+x*2+y, tables A and B
    Count1Codes:TPasLLMAudioMP3Count1Codes;
    Count1Lengths:TPasLLMAudioMP3Count1Lengths;
    // |q|^(4/3), and by the quarter step 2^(step/4) and 2^(-3*step/16)
    Power43:TPasLLMAudioMP3Power43;
    DequantizeGains:TPasLLMAudioMP3ExponentValues;
    QuantizeScales:TPasLLMAudioMP3ExponentValues;
    // The filterbanks: the analysis window, the factors of the halving DCT of the matrixing, the windows of the MDCT,
    // the DCT-IV of 18 and of 6 points with the scale that makes a decoder give back the input, the butterflies of
    // the alias reduction
    AnalysisWindow:TPasLLMAudioMP3AnalysisWindow;
    DCTFactors:TPasLLMAudioMP3DCTValues;
    LongWindows:TPasLLMAudioMP3LongWindows;
    ShortWindow:TPasLLMAudioMP3ShortWindow;
    Transform18:TPasLLMAudioMP3Transform18;
    Transform6:TPasLLMAudioMP3Transform6;
    AliasCS:TPasLLMAudioMP3AliasValues;
    AliasCA:TPasLLMAudioMP3AliasValues;
    // CRC-16 with the reflected polynomial 0xa001, for the check sums of the extension
    CRCTable:TPasLLMAudioMP3CRCTable;

// The modified Bessel function of order 0, for the Kaiser window
function BesselI0(const aValue:TPasLLMDouble):TPasLLMDouble;
var Term,Half:TPasLLMDouble;
    Index:TPasLLMInt32;
begin
 result:=1.0;
 Term:=1.0;
 Half:=aValue*0.5;
 for Index:=1 to 64 do begin
  Term:=Term*sqr(Half/Index);
  result:=result+Term;
  if Term<(result*MP3BesselPrecision) then begin
   break;
  end;
 end;
end;

// The bits a scalefactor of aValue takes at the least
function BitsOf(const aValue:TPasLLMInt32):TPasLLMInt32;
begin
 if aValue<=0 then begin
  result:=0;
 end else if aValue<=1 then begin
  result:=1;
 end else if aValue<=3 then begin
  result:=2;
 end else if aValue<=7 then begin
  result:=3;
 end else begin
  result:=4;
 end;
end;

// The least distance in dB of the noise of a long band below its energy at a Bark
function MaskingDistanceOf(const aBark:TPasLLMDouble):TPasLLMDouble;
begin
 if aBark<=MP3MaskingLowBark then begin
  result:=MP3MaskingLow;
 end else if aBark<=MP3MaskingMiddleBark then begin
  result:=MP3MaskingLow+(((MP3MaskingMiddle-MP3MaskingLow)*(aBark-MP3MaskingLowBark))/(MP3MaskingMiddleBark-MP3MaskingLowBark));
 end else if aBark<=MP3MaskingHighBark then begin
  result:=MP3MaskingMiddle+(((MP3MaskingHigh-MP3MaskingMiddle)*(aBark-MP3MaskingMiddleBark))/(MP3MaskingHighBark-MP3MaskingMiddleBark));
 end else begin
  result:=MP3MaskingHigh;
 end;
end;

// The CRC-16 of the extension carried on over aCount bytes
function UpdateCRC(const aCRC:TPasLLMUInt16;const aData:PPasLLMUInt8;const aCount:TPasLLMInt32):TPasLLMUInt16;
var Index:TPasLLMInt32;
    Source:PPasLLMUInt8;
begin
 result:=aCRC;
 Source:=aData;
 for Index:=0 to aCount-1 do begin
  result:=(result shr 8) xor CRCTable[(result xor Source^) and $ff];
  inc(Source);
 end;
end;

// The DCT-III of aCount (a power of two, 32 at most) values, X[k] = sum of x[n]*cos(pi*(2k+1)*n/(2*aCount)), by
// halving: the even values give a DCT-III of half the length, the odd ones, each added to the one before, another,
// which times 1/(2*cos(pi*(2k+1)/(2*aCount))) is added to the first for X[k] and taken from it for X[aCount-1-k]
procedure DCT3(const aInput,aOutput:PPasLLMAudioMP3DCTValues;const aCount:TPasLLMInt32);
var Half,Index:TPasLLMInt32;
    OddValue:TPasLLMDouble;
    Even,Odds,EvenOutput,OddOutput:TPasLLMAudioMP3DCTValues;
begin
 if aCount=1 then begin
  aOutput^[0]:=aInput^[0];
  exit;
 end;
 Half:=aCount shr 1;
 Even[0]:=aInput^[0];
 Odds[0]:=aInput^[1];
 for Index:=1 to Half-1 do begin
  Even[Index]:=aInput^[Index*2];
  Odds[Index]:=aInput^[(Index*2)+1]+aInput^[(Index*2)-1];
 end;
 DCT3(@Even,@EvenOutput,Half);
 DCT3(@Odds,@OddOutput,Half);
 for Index:=0 to Half-1 do begin
  OddValue:=DCTFactors[(32-aCount)+Index]*OddOutput[Index];
  aOutput^[Index]:=EvenOutput[Index]+OddValue;
  aOutput^[(aCount-1)-Index]:=EvenOutput[Index]-OddValue;
 end;
end;

// The codes of a table of the big values out of the trees of the decoder: each leaf reached by its bits is the code
// of its pair, the first time it is reached
procedure WalkHuffmanTree(const aTable,aOffset:TPasLLMInt32;const aPrefix:TPasLLMUInt32;const aPrefixLength,aWidth:TPasLLMInt32);
var Value,Entry,CodeLength,ValueX,ValueY:TPasLLMInt32;
begin
 for Value:=0 to (1 shl aWidth)-1 do begin
  Entry:=PasLLMAudioMPEGLayer3HuffmanTrees[(PasLLMAudioMPEGLayer3HuffmanTableStart[aTable]+aOffset)+Value];
  if Entry>=0 then begin
   CodeLength:=Entry shr 8;
   ValueX:=Entry and 15;
   ValueY:=(Entry shr 4) and 15;
   if HuffmanLengths[aTable,(ValueX shl 4) or ValueY]=0 then begin
    HuffmanLengths[aTable,(ValueX shl 4) or ValueY]:=aPrefixLength+CodeLength;
    HuffmanCodes[aTable,(ValueX shl 4) or ValueY]:=(aPrefix shl CodeLength) or (TPasLLMUInt32(Value) shr (aWidth-CodeLength));
   end;
  end else begin
   WalkHuffmanTree(aTable,-PasLLMAudioShiftRight32(Entry,3),(aPrefix shl aWidth) or TPasLLMUInt32(Value),aPrefixLength+aWidth,Entry and 7);
  end;
 end;
end;

// The tables every encoder shares
procedure InitializeTables;
const AliasCoefficients:array[0..7] of TPasLLMDouble=(-0.6,-0.535,-0.33,-0.185,-0.095,-0.041,-0.0142,-0.0037);
var Table,Index,Other,ValueX,ValueY,Entry,Extra,Code,CodeLength,Time:TPasLLMInt32;
    Value:TPasLLMUInt32;
begin

 // The Huffman codes, their lengths with the sign bits, the largest value of each table
 FillChar(HuffmanCodes,SizeOf(HuffmanCodes),#0);
 FillChar(HuffmanLengths,SizeOf(HuffmanLengths),#0);
 for Table:=0 to 31 do begin
  TableLinbits[Table]:=PasLLMAudioMPEGLayer3HuffmanLinbits[Table];
  if (Table<>0) and (Table<>4) and (Table<>14) then begin
   WalkHuffmanTree(Table,0,0,0,5);
  end;
  TableLargest[Table]:=0;
  for Index:=0 to 255 do begin
   ValueX:=Index shr 4;
   ValueY:=Index and 15;
   if HuffmanLengths[Table,Index]>0 then begin
    HuffmanCosts[Table,Index]:=(HuffmanLengths[Table,Index]+ord(ValueX<>0))+ord(ValueY<>0);
    TableLargest[Table]:=Max(TableLargest[Table],Max(ValueX,ValueY));
   end else begin
    HuffmanCosts[Table,Index]:=100000;
   end;
  end;
  if TableLinbits[Table]>0 then begin
   TableLargest[Table]:=15+((1 shl TableLinbits[Table])-1);
  end;
 end;
 HuffmanCosts[0,0]:=0;

 // The quadruples: table A as a tree of 4 bits with a second level, table B of 4 bits each
 FillChar(Count1Lengths,SizeOf(Count1Lengths),#0);
 for Index:=0 to 15 do begin
  Entry:=PasLLMAudioMPEGLayer3Count1TableA[Index];
  if (Entry and 8)<>0 then begin
   CodeLength:=Entry and 7;
   if Count1Lengths[0,Entry shr 4]=0 then begin
    Count1Lengths[0,Entry shr 4]:=CodeLength;
    Count1Codes[0,Entry shr 4]:=TPasLLMUInt32(Index) shr (4-CodeLength);
   end;
  end else begin
   Extra:=Entry and 3;
   for Other:=0 to (1 shl Extra)-1 do begin
    Code:=PasLLMAudioMPEGLayer3Count1TableA[(Entry shr 3)+Other];
    CodeLength:=Code and 7;
    if Count1Lengths[0,Code shr 4]=0 then begin
     Count1Lengths[0,Code shr 4]:=CodeLength;
     Count1Codes[0,Code shr 4]:=((TPasLLMUInt32(Index) shl Extra) or TPasLLMUInt32(Other)) shr ((4+Extra)-CodeLength);
    end;
   end;
  end;
  Entry:=PasLLMAudioMPEGLayer3Count1TableB[Index];
  Count1Lengths[1,Entry shr 4]:=Entry and 7;
  Count1Codes[1,Entry shr 4]:=Index;
 end;

 // The quantizer
 for Index:=0 to MP3LargestValue do begin
  Power43[Index]:=Power(Index,MP3FourThirds);
 end;
 for Index:=MP3ExponentMinimum to MP3ExponentMaximum do begin
  DequantizeGains[Index]:=Power(2.0,TPasLLMDouble(Index)*0.25);
  QuantizeScales[Index]:=Power(2.0,-(TPasLLMDouble(Index)*3.0)/16.0);
 end;

 // The analysis window of the standard, C[i] = D[i]/32 (11172-3 C.1.3), and the factors of the halving DCT of the
 // matrixing, 1/(2*cos(pi*(2k+1)/(2n))) for n = 32, 16, 8, 4 and 2, those of n from 32-n on
 for Index:=0 to 511 do begin
  AnalysisWindow[Index]:=TPasLLMDouble(PasLLMAudioMPEGSynthesisWindow[Index])/2097152.0;
 end;
 FillChar(DCTFactors,SizeOf(DCTFactors),#0);
 Table:=32;
 while Table>=2 do begin
  for Index:=0 to (Table shr 1)-1 do begin
   DCTFactors[(32-Table)+Index]:=1.0/(2.0*cos((pi*((2*Index)+1))/(2.0*Table)));
  end;
  Table:=Table shr 1;
 end;

 // The windows of the block types, as the inverse MDCT of Layer III takes them: normal, start, (short), stop; the
 // short one
 for Table:=0 to 3 do begin
  for Time:=0 to 35 do begin
   LongWindows[Table,Time]:=sin((pi/36.0)*(Time+0.5));
  end;
 end;
 for Time:=18 to 23 do begin
  LongWindows[1,Time]:=1.0;
 end;
 for Time:=24 to 29 do begin
  LongWindows[1,Time]:=sin((pi/12.0)*((Time-18)+0.5));
 end;
 for Time:=30 to 35 do begin
  LongWindows[1,Time]:=0.0;
 end;
 for Time:=0 to 5 do begin
  LongWindows[3,Time]:=0.0;
 end;
 for Time:=6 to 11 do begin
  LongWindows[3,Time]:=sin((pi/12.0)*((Time-6)+0.5));
 end;
 for Time:=12 to 17 do begin
  LongWindows[3,Time]:=1.0;
 end;
 for Time:=0 to 11 do begin
  ShortWindow[Time]:=sin((pi/12.0)*(Time+0.5));
 end;

 // The MDCT of n inputs folded to a DCT-IV of n/2 points, cos(pi/(2n)*(2m+1)*(2k+1)); a long block scaled by 1/9
 // and a short one by 1/3, which is what the inverse transform of a decoder takes back to the input
 for Index:=0 to 17 do begin
  for Other:=0 to 17 do begin
   Transform18[Index,Other]:=cos(((pi/72.0)*((2*Other)+1))*((2*Index)+1))/9.0;
  end;
 end;
 for Index:=0 to 5 do begin
  for Other:=0 to 5 do begin
   Transform6[Index,Other]:=cos(((pi/24.0)*((2*Other)+1))*((2*Index)+1))/3.0;
  end;
 end;

 // The alias reduction (11172-3, table B.9)
 for Index:=0 to 7 do begin
  AliasCS[Index]:=1.0/sqrt(1.0+sqr(AliasCoefficients[Index]));
  AliasCA[Index]:=AliasCoefficients[Index]/sqrt(1.0+sqr(AliasCoefficients[Index]));
 end;

 // CRC-16 of the extension
 for Index:=0 to 255 do begin
  Value:=Index;
  for Other:=0 to 7 do begin
   if (Value and 1)<>0 then begin
    Value:=(Value shr 1) xor $a001;
   end else begin
    Value:=Value shr 1;
   end;
  end;
  CRCTable[Index]:=Value;
 end;

end;

{ TPasLLMAudioMP3EncoderBitWriter }

procedure TPasLLMAudioMP3EncoderBitWriter.Clear;
begin
 Count:=0;
 Accumulator:=0;
 AccumulatorBits:=0;
end;

procedure TPasLLMAudioMP3EncoderBitWriter.PutBits(const aValue:TPasLLMUInt32;const aCount:TPasLLMInt32);
begin
 if aCount<=0 then begin
  exit;
 end;
 Accumulator:=(Accumulator shl aCount) or (TPasLLMUInt64(aValue) and ((TPasLLMUInt64(1) shl aCount)-1));
 inc(AccumulatorBits,aCount);
 while AccumulatorBits>=8 do begin
  dec(AccumulatorBits,8);
  if Count>=length(Bytes) then begin
   SetLength(Bytes,(Count*2)+4096);
  end;
  Bytes[Count]:=TPasLLMUInt8(Accumulator shr AccumulatorBits);
  inc(Count);
 end;
 Accumulator:=Accumulator and ((TPasLLMUInt64(1) shl AccumulatorBits)-1);
end;

procedure TPasLLMAudioMP3EncoderBitWriter.Align;
begin
 if AccumulatorBits>0 then begin
  PutBits(0,8-AccumulatorBits);
 end;
end;

function TPasLLMAudioMP3EncoderBitWriter.BitCount:TPasLLMInt64;
begin
 result:=(TPasLLMInt64(Count)*8)+AccumulatorBits;
end;

{ TPasLLMAudioMP3EncoderResampler }

constructor TPasLLMAudioMP3EncoderResampler.Create(const aInputRate,aOutputRate,aChannels:TPasLLMInt32);
var Index,Count,Channel,Divisor,Other,Phases:TPasLLMInt32;
    Ratio,Distance,Value:TPasLLMDouble;
begin
 inherited Create;
 fInputRate:=aInputRate;
 fOutputRate:=aOutputRate;
 fChannels:=aChannels;

 // The cutoff a little below half the lower rate, the sinc as wide as Width samples of the lower rate
 Ratio:=Min(1.0,aOutputRate/aInputRate);
 fCutoff:=MP3ResamplerCutoff*Ratio;
 fHalfWidth:=Min(Ceil(Width/Ratio),4096);
 Count:=(fHalfWidth*KernelSteps)+2;
 fKernel:=nil;
 SetLength(fKernel,Count);
 for Index:=0 to Count-1 do begin
  Distance:=Index/KernelSteps;
  if Distance>=fHalfWidth then begin
   fKernel[Index]:=0.0;
  end else begin
   if Index=0 then begin
    Value:=2.0*fCutoff;
   end else begin
    Value:=sin(((2.0*pi)*fCutoff)*Distance)/(pi*Distance);
   end;
   fKernel[Index]:=Value*(BesselI0(Beta*sqrt(1.0-sqr(Distance/fHalfWidth)))/BesselI0(Beta));
  end;
 end;

 // The positions of the outputs between the inputs repeat after output rate/gcd outputs: where these are few, the
 // weights of each such phase once, summed to one
 Divisor:=aInputRate;
 Other:=aOutputRate;
 while Other<>0 do begin
  Index:=Divisor mod Other;
  Divisor:=Other;
  Other:=Index;
 end;
 fDivisor:=Divisor;
 Phases:=aOutputRate div Divisor;
 fPhaseWeights:=nil;
 if (Phases<=MaximumPhases) and (((TPasLLMInt64(Phases)*fHalfWidth)*2)<=MaximumWeights) then begin
  SetLength(fPhaseWeights,Phases*(fHalfWidth*2));
  for Index:=0 to Phases-1 do begin
   Value:=0.0;
   for Other:=0 to (fHalfWidth*2)-1 do begin
    Distance:=abs(((Index*Divisor)/aOutputRate)-((Other+1)-fHalfWidth));
    fPhaseWeights[((Index*fHalfWidth)*2)+Other]:=Weight(Distance);
    Value:=Value+fPhaseWeights[((Index*fHalfWidth)*2)+Other];
   end;
   if Value<>0.0 then begin
    for Other:=0 to (fHalfWidth*2)-1 do begin
     fPhaseWeights[((Index*fHalfWidth)*2)+Other]:=fPhaseWeights[((Index*fHalfWidth)*2)+Other]/Value;
    end;
   end;
  end;
 end;

 for Channel:=0 to 1 do begin
  fHistory[Channel]:=nil;
 end;
 fHistoryStart:=0;
 fHistoryCount:=0;
 fInputCount:=0;
 fOutputCount:=0;
end;

destructor TPasLLMAudioMP3EncoderResampler.Destroy;
var Channel:TPasLLMInt32;
begin
 fKernel:=nil;
 fPhaseWeights:=nil;
 for Channel:=0 to 1 do begin
  fHistory[Channel]:=nil;
 end;
 inherited Destroy;
end;

// The kernel at a distance from its middle in input samples, between its steps taken along a straight line
function TPasLLMAudioMP3EncoderResampler.Weight(const aDistance:TPasLLMDouble):TPasLLMDouble;
var Position,Fraction:TPasLLMDouble;
    Index:TPasLLMInt32;
begin
 Position:=aDistance*KernelSteps;
 Index:=trunc(Position);
 if Index>=(length(fKernel)-1) then begin
  result:=0.0;
 end else begin
  Fraction:=Position-Index;
  result:=fKernel[Index]+((fKernel[Index+1]-fKernel[Index])*Fraction);
 end;
end;

// The input appended to the history, which first lets go of what no output still needs
procedure TPasLLMAudioMP3EncoderResampler.Append(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
var Needed:TPasLLMInt64;
    Drop,Channel,Frame:TPasLLMInt32;
    Source:PPasLLMDouble;
begin
 Needed:=(((fOutputCount*fInputRate) div fOutputRate)-fHalfWidth)+1;
 Drop:=Min(Max(Needed-fHistoryStart,0),fHistoryCount);
 if Drop>=4096 then begin
  for Channel:=0 to fChannels-1 do begin
   Move(fHistory[Channel][Drop],fHistory[Channel][0],(fHistoryCount-Drop)*SizeOf(TPasLLMDouble));
  end;
  dec(fHistoryCount,Drop);
  inc(fHistoryStart,Drop);
 end;
 if (fHistoryCount+aFrames)>length(fHistory[0]) then begin
  for Channel:=0 to fChannels-1 do begin
   SetLength(fHistory[Channel],((fHistoryCount+aFrames)*2)+4096);
  end;
 end;
 Source:=aSamples;
 for Frame:=0 to aFrames-1 do begin
  for Channel:=0 to fChannels-1 do begin
   fHistory[Channel][fHistoryCount+Frame]:=Source^;
   inc(Source);
  end;
 end;
 inc(fHistoryCount,aFrames);
 inc(fInputCount,aFrames);
end;

// Output frames up to aLimit: each from the taps around its position, the kernel summed to one; while the input does
// not reach its last tap only where aComplete says it never will
function TPasLLMAudioMP3EncoderResampler.Produce(const aLimit:TPasLLMInt64;const aComplete:boolean;var aOutput:TPasLLMAudioMP3EncoderValues):TPasLLMInt32;
var Base,Index,Position:TPasLLMInt64;
    Tap,Channel,Offset,Place,Phase:TPasLLMInt32;
    Fraction,Sum,Value:TPasLLMDouble;
    Sums:array[0..1] of TPasLLMDouble;
    Weights,Source:PPasLLMDouble;
begin
 result:=0;
 while fOutputCount<aLimit do begin
  Position:=fOutputCount*fInputRate;
  Base:=Position div fOutputRate;
  if (not aComplete) and ((Base+fHalfWidth)>=fInputCount) then begin
   break;
  end;
  Sums[0]:=0.0;
  Sums[1]:=0.0;
  if (length(fPhaseWeights)>0) and (((Base+1)-fHalfWidth)>=0) and ((Base+fHalfWidth)<fInputCount) then begin

   // All taps within the input, the weights of the phase ready
   Phase:=(Position mod fOutputRate) div fDivisor;
   for Channel:=0 to fChannels-1 do begin
    Weights:=@fPhaseWeights[(Phase*fHalfWidth)*2];
    Source:=@fHistory[Channel][((Base+1)-fHalfWidth)-fHistoryStart];
    Value:=0.0;
    for Tap:=0 to (fHalfWidth*2)-1 do begin
     Value:=Value+(Weights^*Source^);
     inc(Weights);
     inc(Source);
    end;
    Sums[Channel]:=Value;
   end;
   Sum:=1.0;

  end else begin

   // At the edges, or where the phases are too many, each weight from the kernel
   Fraction:=(Position mod fOutputRate)/fOutputRate;
   Sum:=0.0;
   for Tap:=1-fHalfWidth to fHalfWidth do begin
    Value:=Weight(abs(Fraction-Tap));
    Sum:=Sum+Value;
    Index:=Base+Tap;
    if (Index>=0) and (Index<fInputCount) then begin
     Offset:=Index-fHistoryStart;
     for Channel:=0 to fChannels-1 do begin
      Sums[Channel]:=Sums[Channel]+(Value*fHistory[Channel][Offset]);
     end;
    end;
   end;
   if Sum<>0.0 then begin
    Sum:=1.0/Sum;
   end;

  end;
  Place:=result*fChannels;
  if (Place+fChannels)>length(aOutput) then begin
   SetLength(aOutput,((Place+fChannels)*2)+1024);
  end;
  for Channel:=0 to fChannels-1 do begin
   aOutput[Place+Channel]:=Sums[Channel]*Sum;
  end;
  inc(result);
  inc(fOutputCount);
 end;
end;

function TPasLLMAudioMP3EncoderResampler.Process(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32;var aOutput:TPasLLMAudioMP3EncoderValues):TPasLLMInt32;
begin
 if aFrames>0 then begin
  Append(aSamples,aFrames);
 end;
 result:=Produce(high(TPasLLMInt64),false,aOutput);
end;

function TPasLLMAudioMP3EncoderResampler.Flush(var aOutput:TPasLLMAudioMP3EncoderValues):TPasLLMInt32;
begin
 result:=Produce(((fInputCount*fOutputRate)+(fInputRate div 2)) div fInputRate,true,aOutput);
end;

{ TPasLLMAudioMP3Encoder }

constructor TPasLLMAudioMP3Encoder.Create(const aStream:TStream;const aSampleRate,aChannels:TPasLLMInt32;const aMode:TPasLLMAudioMP3EncoderMode;
                                          const aBitRate,aQuality:TPasLLMInt32;const aTags:TPasLLMAudioTags);
var Index,Channel,Best,Distance,Needed:TPasLLMInt32;
    Tag:TPasLLMAudioMP3EncoderBytes;
begin
 inherited Create;
 if (aChannels<1) or (aChannels>2) then begin
  raise EPasLLMAudio.Create('MP3: 1 or 2 channels');
 end;
 if aSampleRate<1 then begin
  raise EPasLLMAudio.Create('MP3: a sample rate of 1 Hz and more');
 end;
 fStream:=aStream;
 fTags:=aTags;
 fInputSampleRate:=aSampleRate;
 fSampleRate:=OutputSampleRate(aSampleRate);
 fChannels:=aChannels;
 fMode:=aMode;
 fQuality:=Min(Max(aQuality,MinimumQuality),MaximumQuality);
 fQualityOffset:=MP3QualityOffsets[fQuality];

 // The format at the rate
 fRateNumber:=0;
 for Index:=0 to 8 do begin
  if MP3SampleRates[Index]=fSampleRate then begin
   fRateNumber:=Index;
  end;
 end;
 fMPEG1:=fRateNumber>=6;
 if fMPEG1 then begin
  fGranules:=2;
  if fChannels=1 then begin
   fSideInfoBytes:=17;
  end else begin
   fSideInfoBytes:=32;
  end;
 end else begin
  fGranules:=1;
  if fChannels=1 then begin
   fSideInfoBytes:=9;
  end else begin
   fSideInfoBytes:=17;
  end;
 end;

 // The bit rate of CBR: the legal one nearest to the one asked for
 fBitRateIndex:=1;
 Best:=high(TPasLLMInt32);
 for Index:=1 to 14 do begin
  Distance:=abs(BitRateOfIndex(Index)-aBitRate);
  if Distance<Best then begin
   Best:=Distance;
   fBitRateIndex:=Index;
  end;
 end;
 fBitRate:=BitRateOfIndex(fBitRateIndex);

 // The models of each channel
 for Channel:=0 to 1 do begin
  fLongModels[Channel]:=nil;
  fShortModels[Channel]:=nil;
 end;
 for Channel:=0 to fChannels-1 do begin
  fLongModels[Channel]:=TPasLLMAudioPsychoacoustics.Create(fSampleRate,1024);
  fShortModels[Channel]:=TPasLLMAudioPsychoacoustics.Create(fSampleRate,256);
 end;

 // The bands, the lowpass
 SetupBands;
 SetupLowpass;

 // The reservoir: as far as main_data_begin reaches, at every bit rate. The buffer of 7680 bits the standard gives
 // a decoder would leave none at the highest rates, but decoders keep the 511 bytes in any case, and streams have
 // long used them so
 if fMPEG1 then begin
  fReservoirMaximum:=511;
 end else begin
  fReservoirMaximum:=255;
 end;
 fReservoir:=0;
 fPaddingRemainder:=0;
 fHardness:=1.0;
 fOffset:=0.0;

 // The resampler where the rate needs one, the input, the filterbanks and the granules
 if fSampleRate<>fInputSampleRate then begin
  fResampler:=TPasLLMAudioMP3EncoderResampler.Create(fInputSampleRate,fSampleRate,fChannels);
 end else begin
  fResampler:=nil;
 end;
 fResampled:=nil;
 FillChar(fInput,SizeOf(fInput),#0);
 FillChar(fSubbands,SizeOf(fSubbands),#0);
 FillChar(fAnalyses,SizeOf(fAnalyses),#0);
 FillChar(fAttackEnergies,SizeOf(fAttackEnergies),#0);
 FillChar(fAttackFlags,SizeOf(fAttackFlags),#0);
 FillChar(fFrame,SizeOf(fFrame),#0);
 for Index:=0 to 2 do begin
  fWantShort[Index]:=false;
  fBlockTypes[Index]:=0;
 end;
 fInputFill:=0;
 fInputFrames:=0;
 fArrived:=0;
 fMidSide:=false;
 fSCFSI[0]:=0;
 fSCFSI[1]:=0;

 // The streams of bits and the frames
 fMainWriter.Bytes:=nil;
 fMainWriter.Clear;
 fSideWriter.Bytes:=nil;
 fSideWriter.Clear;
 fMainData:=nil;
 fMainDataBase:=0;
 fMainDataEnd:=0;
 fPayloadEnd:=0;
 fPendingCount:=0;
 fFrameBuffer:=nil;
 fFrameCount:=0;
 fAudioBytes:=0;
 fFrameOffsets:=nil;
 fMusicCRC:=0;
 fLowestBitRate:=0;
 fFinished:=false;

 // The tag, then the Info frame: of the bit rate of CBR where the tag fits into it, else of the lowest that holds it
 // (4 bytes of header, the side information, 120 of Xing and 36 of the extension)
 fStreamStart:=fStream.Position;
 Tag:=BuildTag(false);
 fTagBytes:=length(Tag);
 if fTagBytes>0 then begin
  fStream.WriteBuffer(Tag[0],fTagBytes);
 end;
 Needed:=(4+fSideInfoBytes)+156;
 if (fMode=TPasLLMAudioMP3EncoderMode.CBR) and (FrameBytesOf(fBitRateIndex,false)>=Needed) then begin
  fInfoBitRateIndex:=fBitRateIndex;
 end else begin
  fInfoBitRateIndex:=14;
  for Index:=14 downto 1 do begin
   if FrameBytesOf(Index,false)>=Needed then begin
    fInfoBitRateIndex:=Index;
   end;
  end;
 end;
 fInfoBytes:=FrameBytesOf(fInfoBitRateIndex,false);
 fInfoPosition:=fStream.Position;
 WriteInfoFrame;
end;

destructor TPasLLMAudioMP3Encoder.Destroy;
var Channel:TPasLLMInt32;
begin
 for Channel:=0 to 1 do begin
  FreeAndNil(fLongModels[Channel]);
  FreeAndNil(fShortModels[Channel]);
 end;
 FreeAndNil(fResampler);
 fResampled:=nil;
 fMainWriter.Bytes:=nil;
 fSideWriter.Bytes:=nil;
 fMainData:=nil;
 fFrameBuffer:=nil;
 fFrameOffsets:=nil;
 inherited Destroy;
end;

class function TPasLLMAudioMP3Encoder.OutputSampleRate(const aSampleRate:TPasLLMInt32):TPasLLMInt32;
var Index,Distance,Best:TPasLLMInt32;
begin
 result:=48000;
 if aSampleRate>=48000 then begin
  exit;
 end;
 Best:=high(TPasLLMInt32);
 for Index:=0 to 8 do begin
  Distance:=abs(MP3SampleRates[Index]-aSampleRate);
  if (Distance<Best) or ((Distance=Best) and (MP3SampleRates[Index]>result)) then begin
   Best:=Distance;
   result:=MP3SampleRates[Index];
  end;
 end;
end;

class function TPasLLMAudioMP3Encoder.BitRatesOf(const aOutputSampleRate:TPasLLMInt32):TPasLLMAudioMP3EncoderBitRates;
var Index,Rate:TPasLLMInt32;
begin
 Rate:=OutputSampleRate(aOutputSampleRate);
 result:=nil;
 SetLength(result,14);
 for Index:=1 to 14 do begin
  if Rate>=32000 then begin
   result[Index-1]:=MP3BitRatesMPEG1[Index];
  end else begin
   result[Index-1]:=MP3BitRatesMPEG2[Index];
  end;
 end;
end;

function TPasLLMAudioMP3Encoder.BitRateOfIndex(const aIndex:TPasLLMInt32):TPasLLMInt32;
begin
 if fMPEG1 then begin
  result:=MP3BitRatesMPEG1[aIndex];
 end else begin
  result:=MP3BitRatesMPEG2[aIndex];
 end;
end;

// The bytes of a frame of a bit rate with its header: 144000 (MPEG-2 and 2.5: 72000) times the bit rate in kbit/s
// over the rate, and a byte more where it is padded
function TPasLLMAudioMP3Encoder.FrameBytesOf(const aIndex:TPasLLMInt32;const aPadding:boolean):TPasLLMInt32;
begin
 if fMPEG1 then begin
  result:=(144000*BitRateOfIndex(aIndex)) div fSampleRate;
 end else begin
  result:=(72000*BitRateOfIndex(aIndex)) div fSampleRate;
 end;
 if aPadding then begin
  inc(result);
 end;
end;

// The edges of the bands at the rate out of the widths of the decoder's tables, those of the short bands in the
// order of the coding, where region 1 begins with window switching, the least distances of the noise, the lines of
// the models within each band, the thresholds in quiet
procedure TPasLLMAudioMP3Encoder.SetupBands;
var Row,Band,Window,Line,BandWidth:TPasLLMInt32;
    Distance,Lowest:TPasLLMDouble;

 function LineOf(const aFrequency:TPasLLMDouble;const aSize:TPasLLMInt32):TPasLLMInt32;
 begin
  result:=Min(Max(round((aFrequency*aSize)/fSampleRate),0),aSize shr 1);
 end;

begin
 Row:=Max(fRateNumber-1,0);
 fLongEdges[0]:=0;
 for Band:=0 to 21 do begin
  fLongEdges[Band+1]:=fLongEdges[Band]+PasLLMAudioMPEGLayer3BandsLong[Row,Band];
 end;
 fShortEdges[0]:=0;
 for Band:=0 to 12 do begin
  fShortEdges[Band+1]:=fShortEdges[Band]+PasLLMAudioMPEGLayer3BandsShort[Row,Band*3];
 end;
 for Band:=0 to 12 do begin
  BandWidth:=fShortEdges[Band+1]-fShortEdges[Band];
  for Window:=0 to 2 do begin
   fShortCodedEdges[(Band*3)+Window]:=(fShortEdges[Band]*3)+(Window*BandWidth);
  end;
 end;
 fShortCodedEdges[39]:=MP3Lines;
 fShortRegion1:=fShortEdges[3]*3;
 fSwitchRegion1:=fLongEdges[8];

 // The least distance of the noise below the energy, by the Bark of the middle of each band
 for Band:=0 to 21 do begin
  fLongMinimumRatio[Band]:=Power(10.0,-(MP3DecibelScale*MaskingDistanceOf(TPasLLMAudioPsychoacoustics.BarkOf(((TPasLLMDouble(fLongEdges[Band]+fLongEdges[Band+1])*0.5)*fSampleRate)/1152.0))));
 end;
 for Band:=0 to 12 do begin
  Distance:=MaskingDistanceOf(TPasLLMAudioPsychoacoustics.BarkOf(((TPasLLMDouble(fShortEdges[Band]+fShortEdges[Band+1])*0.5)*fSampleRate)/384.0));
  Distance:=Max(Distance-MP3MaskingShort,TPasLLMAudioPsychoacoustics.NoiseMasking);
  for Window:=0 to 2 do begin
   fShortMinimumRatio[(Band*3)+Window]:=Power(10.0,-(MP3DecibelScale*Distance));
  end;
 end;

 // The lines of the models within each band, at least one, and the factor that takes a sum over them into the scale
 // of the MDCT: the models hold a sine of full scale as 3*size^2/32, the MDCT as 1 in a long block and in each window
 // of a short one, and the lines of the models may span a little more or less than the band
 FillChar(fLongFromLines,SizeOf(fLongFromLines),#0);
 FillChar(fLongToLines,SizeOf(fLongToLines),#0);
 FillChar(fShortFromLines,SizeOf(fShortFromLines),#0);
 FillChar(fShortToLines,SizeOf(fShortToLines),#0);
 FillChar(fLongScales,SizeOf(fLongScales),#0);
 FillChar(fShortScales,SizeOf(fShortScales),#0);
 for Band:=0 to 21 do begin
  fLongFromLines[Band]:=Min(LineOf((TPasLLMDouble(fLongEdges[Band])*fSampleRate)/1152.0,1024),511);
  fLongToLines[Band]:=Max(LineOf((TPasLLMDouble(fLongEdges[Band+1])*fSampleRate)/1152.0,1024),fLongFromLines[Band]+1);
  fLongScales[Band]:=(32.0/(3.0*sqr(TPasLLMDouble(1024))))*
                     ((TPasLLMDouble(fLongEdges[Band+1]-fLongEdges[Band])*1024.0)/(TPasLLMDouble(fLongToLines[Band]-fLongFromLines[Band])*1152.0));
 end;
 for Band:=0 to 12 do begin
  fShortFromLines[Band]:=Min(LineOf((TPasLLMDouble(fShortEdges[Band])*fSampleRate)/384.0,256),127);
  fShortToLines[Band]:=Max(LineOf((TPasLLMDouble(fShortEdges[Band+1])*fSampleRate)/384.0,256),fShortFromLines[Band]+1);
  fShortScales[Band]:=(32.0/(3.0*sqr(TPasLLMDouble(256))))*
                      ((TPasLLMDouble(fShortEdges[Band+1]-fShortEdges[Band])*256.0)/(TPasLLMDouble(fShortToLines[Band]-fShortFromLines[Band])*384.0));
 end;

 // The threshold in quiet of each entry in the scale of the MDCT, as tuning of the encoder that of the lowest the
 // model holds for any of its lines on every line: the noise of a band spreads evenly over all of its lines, so that
 // its line most sensitive to it sets what each may carry. The threshold rises so steeply at the bottom that the sum
 // over the lines would let the lowest band carry noise that is heard at its top, most of all in quiet passages
 FillChar(fLongQuiet,SizeOf(fLongQuiet),#0);
 FillChar(fShortQuiet,SizeOf(fShortQuiet),#0);
 for Band:=0 to 21 do begin
  Lowest:=Infinity;
  for Line:=fLongFromLines[Band] to fLongToLines[Band]-1 do begin
   Lowest:=Min(Lowest,fLongModels[0].Quiet[Line]);
  end;
  fLongQuiet[Band]:=(Lowest*(fLongToLines[Band]-fLongFromLines[Band]))*fLongScales[Band];
 end;
 for Band:=0 to 12 do begin
  Lowest:=Infinity;
  for Line:=fShortFromLines[Band] to fShortToLines[Band]-1 do begin
   Lowest:=Min(Lowest,fShortModels[0].Quiet[Line]);
  end;
  for Window:=0 to 2 do begin
   fShortQuiet[(Band*3)+Window]:=(Lowest*(fShortToLines[Band]-fShortFromLines[Band]))*fShortScales[Band];
  end;
 end;
end;

// The lowpass: for CBR by the bits per sample of a channel, for VBR by the quality, never above MP3LowpassHighest;
// each line passed by a raised cosine around it
procedure TPasLLMAudioMP3Encoder.SetupLowpass;
var Index,Band,Line,ShortLine:TPasLLMInt32;
    BitsPerSample,Fraction,Frequency,LowFrequency,HighFrequency:TPasLLMDouble;

 function GainOf(const aFrequency:TPasLLMDouble):TPasLLMDouble;
 begin
  if aFrequency<=LowFrequency then begin
   result:=1.0;
  end else if aFrequency>=HighFrequency then begin
   result:=0.0;
  end else begin
   result:=0.5*(1.0+cos((pi*(aFrequency-LowFrequency))/(HighFrequency-LowFrequency)));
  end;
 end;

begin
 if fMode=TPasLLMAudioMP3EncoderMode.CBR then begin
  BitsPerSample:=(TPasLLMDouble(fBitRate)*1000.0)/(fSampleRate*(1.0+(MP3LowpassSecondChannel*(fChannels-1))));
  if BitsPerSample<=MP3LowpassBits[0] then begin
   Fraction:=MP3LowpassFractions[0];
  end else if BitsPerSample>=MP3LowpassBits[10] then begin
   Fraction:=MP3LowpassFractions[10];
  end else begin
   Index:=0;
   while BitsPerSample>MP3LowpassBits[Index+1] do begin
    inc(Index);
   end;
   Fraction:=MP3LowpassFractions[Index]+
             ((MP3LowpassFractions[Index+1]-MP3LowpassFractions[Index])*
              ((BitsPerSample-MP3LowpassBits[Index])/(MP3LowpassBits[Index+1]-MP3LowpassBits[Index])));
  end;
 end else begin
  Fraction:=MP3QualityLowpass[fQuality];
 end;
 fLowpassFrequency:=Min((Fraction*0.5)*fSampleRate,MP3LowpassHighest);
 LowFrequency:=fLowpassFrequency*MP3LowpassLow;
 HighFrequency:=fLowpassFrequency*MP3LowpassHigh;

 for Line:=0 to MP3Lines-1 do begin
  fLongLowpass[Line]:=GainOf(((TPasLLMDouble(Line)+0.5)*fSampleRate)/1152.0);
 end;
 for Band:=0 to 38 do begin
  for Line:=fShortCodedEdges[Band] to fShortCodedEdges[Band+1]-1 do begin
   ShortLine:=fShortEdges[Band div 3]+(Line-fShortCodedEdges[Band]);
   Frequency:=((TPasLLMDouble(ShortLine)+0.5)*fSampleRate)/384.0;
   fShortLowpass[Line]:=GainOf(Frequency);
  end;
 end;
end;

// The tag of ID3v2.4: a text frame of UTF-8 for each tag given, the comment in COMM, and room behind them; at the end
// the length in milliseconds goes into that room, so that the tag keeps its size. Nothing where no tag is given
function TPasLLMAudioMP3Encoder.BuildTag(const aFinal:boolean):TPasLLMAudioMP3EncoderBytes;
const Room=32;
var Count,Size,Index:TPasLLMInt32;

 procedure PutByte(const aValue:TPasLLMUInt8);
 begin
  if Count>=length(result) then begin
   SetLength(result,(Count*2)+256);
  end;
  result[Count]:=aValue;
  inc(Count);
 end;

 procedure PutSyncSafe(const aValue:TPasLLMUInt32);
 begin
  PutByte((aValue shr 21) and $7f);
  PutByte((aValue shr 14) and $7f);
  PutByte((aValue shr 7) and $7f);
  PutByte(aValue and $7f);
 end;

 procedure PutText(const aText:TPasLLMRawByteString);
 var TextIndex:TPasLLMInt32;
 begin
  for TextIndex:=1 to length(aText) do begin
   PutByte(ord(aText[TextIndex]));
  end;
 end;

 procedure PutFrame(const aID:TPasLLMRawByteString;const aText:TPasLLMUTF8String;const aComment:boolean);
 begin
  if length(aText)=0 then begin
   exit;
  end;
  PutText(aID);
  if aComment then begin
   PutSyncSafe(length(aText)+5);
  end else begin
   PutSyncSafe(length(aText)+1);
  end;
  PutByte(0);
  PutByte(0);
  PutByte(3);
  if aComment then begin
   PutText('eng');
   PutByte(0);
  end;
  PutText(aText);
 end;

begin
 result:=nil;
 Count:=0;
 if (length(fTags.Title)=0) and (length(fTags.Artist)=0) and (length(fTags.Album)=0) and (length(fTags.Genre)=0) and
    (length(fTags.Year)=0) and (length(fTags.Comment)=0) and (length(fTags.Software)=0) then begin
  exit;
 end;

 // The header, its size filled in below
 PutText('ID3');
 PutByte(4);
 PutByte(0);
 PutByte(0);
 PutSyncSafe(0);

 // The frames, and the room
 PutFrame('TIT2',fTags.Title,false);
 PutFrame('TPE1',fTags.Artist,false);
 PutFrame('TALB',fTags.Album,false);
 PutFrame('TCON',fTags.Genre,false);
 PutFrame('TDRC',fTags.Year,false);
 PutFrame('COMM',fTags.Comment,true);
 PutFrame('TSSE',fTags.Software,false);
 Size:=Count+Room;
 if aFinal and (fSampleRate>0) then begin
  PutFrame('TLEN',TPasLLMUTF8String(IntToStr((fInputFrames*1000) div fSampleRate)),false);
 end;
 while Count<Size do begin
  PutByte(0);
 end;
 SetLength(result,Count);

 // The size behind the header, synchsafe
 Index:=Count-10;
 result[6]:=(Index shr 21) and $7f;
 result[7]:=(Index shr 14) and $7f;
 result[8]:=(Index shr 7) and $7f;
 result[9]:=Index and $7f;
end;

// The Info frame at its place: a frame of silence (all of its side information nought) whose main data holds the tag
// of Xing, named Info for CBR, with the count of the frames and the bytes, the table to seek and the quality, and
// behind it the extension with the delay and the padding of gapless playback
procedure TPasLLMAudioMP3Encoder.WriteInfoFrame;
var Frame:TPasLLMAudioMP3EncoderBytes;
    Position,Index,Padding,Quality,Method,Misc,Lowpass,SourceRate,TOCValue:TPasLLMInt32;
    TotalBytes:TPasLLMInt64;
    CRC:TPasLLMUInt16;

 procedure PutByte(const aValue:TPasLLMUInt8);
 begin
  if Position<length(Frame) then begin
   Frame[Position]:=aValue;
  end;
  inc(Position);
 end;

 procedure Put32(const aValue:TPasLLMUInt32);
 begin
  PutByte((aValue shr 24) and $ff);
  PutByte((aValue shr 16) and $ff);
  PutByte((aValue shr 8) and $ff);
  PutByte(aValue and $ff);
 end;

 procedure Put16(const aValue:TPasLLMUInt32);
 begin
  PutByte((aValue shr 8) and $ff);
  PutByte(aValue and $ff);
 end;

begin
 Frame:=nil;
 SetLength(Frame,fInfoBytes);
 FillChar(Frame[0],fInfoBytes,#0);

 // The header and the side information, which stays nought
 fSideWriter.Clear;
 fSideWriter.PutBits($7ff,11);
 if fMPEG1 then begin
  fSideWriter.PutBits(3,2);
 end else if fRateNumber>=3 then begin
  fSideWriter.PutBits(2,2);
 end else begin
  fSideWriter.PutBits(0,2);
 end;
 fSideWriter.PutBits(1,2);
 fSideWriter.PutBits(1,1);
 fSideWriter.PutBits(fInfoBitRateIndex,4);
 fSideWriter.PutBits(fRateNumber mod 3,2);
 fSideWriter.PutBits(0,1);
 fSideWriter.PutBits(0,1);
 if fChannels=1 then begin
  fSideWriter.PutBits(3,2);
 end else begin
  fSideWriter.PutBits(1,2);
 end;
 fSideWriter.PutBits(0,2);
 fSideWriter.PutBits(0,1);
 fSideWriter.PutBits(1,1);
 fSideWriter.PutBits(0,2);
 Move(fSideWriter.Bytes[0],Frame[0],4);
 Position:=4+fSideInfoBytes;

 // Xing: its name, the flags of frames, bytes, table and quality, and these
 TotalBytes:=fInfoBytes+fAudioBytes;
 if fMode=TPasLLMAudioMP3EncoderMode.CBR then begin
  PutByte(ord('I'));
  PutByte(ord('n'));
  PutByte(ord('f'));
  PutByte(ord('o'));
 end else begin
  PutByte(ord('X'));
  PutByte(ord('i'));
  PutByte(ord('n'));
  PutByte(ord('g'));
 end;
 Put32($0000000f);
 Put32(TPasLLMUInt32(fFrameCount));
 Put32(TPasLLMUInt32(TotalBytes));
 for Index:=0 to 99 do begin
  if (fFrameCount>0) and (fAudioBytes>0) then begin
   TOCValue:=(fFrameOffsets[(Index*fFrameCount) div 100]*256) div fAudioBytes;
   TOCValue:=Min(Max(TOCValue,0),255);
  end else begin
   TOCValue:=(Index*256) div 100;
  end;
  PutByte(TOCValue);
 end;
 if fMode=TPasLLMAudioMP3EncoderMode.CBR then begin
  Quality:=100;
 end else begin
  Quality:=100-(10*fQuality);
 end;
 Put32(Quality);

 // The extension: the version, the revision with the method (1 CBR, 4 VBR), the lowpass in 100 Hz, peak and replay
 // gains not given, flags, the bit rate (VBR: the lowest), the delay and the padding in 12 bits each, the stereo mode
 // and the rate of the source, the gain, the preset, the length of the stream from this frame on, the check sums of
 // the frames after this one and of this frame up to its own
 for Index:=1 to 9 do begin
  if Index<=length(ExtensionVersion) then begin
   PutByte(ord(ExtensionVersion[Index]));
  end else begin
   PutByte(0);
  end;
 end;
 if fMode=TPasLLMAudioMP3EncoderMode.CBR then begin
  Method:=1;
 end else begin
  Method:=4;
 end;
 PutByte(Method);
 Lowpass:=Min(Max(round(fLowpassFrequency/100.0),0),255);
 PutByte(Lowpass);
 Put32(0);
 Put16(0);
 Put16(0);
 PutByte(0);
 if fMode=TPasLLMAudioMP3EncoderMode.CBR then begin
  PutByte(Min(fBitRate,255));
 end else begin
  PutByte(Min(fLowestBitRate,255));
 end;
 if fFinished then begin
  Padding:=(((fFrameCount*fGranules)*MP3Lines)-EncoderDelay)-fInputFrames;
  Padding:=Min(Max(Padding,0),4095);
 end else begin
  Padding:=0;
 end;
 PutByte((EncoderDelay shr 4) and $ff);
 PutByte(((EncoderDelay and $0f) shl 4) or ((Padding shr 8) and $0f));
 PutByte(Padding and $ff);
 if fInputSampleRate<=32000 then begin
  SourceRate:=0;
 end else if fInputSampleRate<=44100 then begin
  SourceRate:=1;
 end else if fInputSampleRate<=48000 then begin
  SourceRate:=2;
 end else begin
  SourceRate:=3;
 end;
 if fChannels=1 then begin
  Misc:=SourceRate shl 6;
 end else begin
  Misc:=(SourceRate shl 6) or (3 shl 2);
 end;
 PutByte(Misc);
 PutByte(0);
 Put16(0);
 Put32(TPasLLMUInt32(TotalBytes));
 Put16(fMusicCRC);
 CRC:=UpdateCRC(0,@Frame[0],Position);
 Put16(CRC);

 // Into its place
 fStream.Position:=fInfoPosition;
 fStream.WriteBuffer(Frame[0],fInfoBytes);
end;

// Interleaved samples (or silence) into the granule being gathered, each full granule on its way
procedure TPasLLMAudioMP3Encoder.Feed(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32;const aSilent:boolean);
var Taken,Count,Frame,Channel:TPasLLMInt32;
    Source:PPasLLMDouble;
begin
 Source:=aSamples;
 Taken:=0;
 while Taken<aFrames do begin
  Count:=Min(aFrames-Taken,MP3Lines-fInputFill);
  if aSilent then begin
   for Channel:=0 to fChannels-1 do begin
    for Frame:=0 to Count-1 do begin
     fInput[Channel][(1152+fInputFill)+Frame]:=0.0;
    end;
   end;
  end else begin
   for Frame:=0 to Count-1 do begin
    for Channel:=0 to fChannels-1 do begin
     fInput[Channel][(1152+fInputFill)+Frame]:=Source^;
     inc(Source);
    end;
   end;
   inc(fInputFrames,Count);
  end;
  inc(fInputFill,Count);
  inc(Taken,Count);
  if fInputFill=MP3Lines then begin
   GranuleArrived;
   fInputFill:=0;
  end;
 end;
end;

// The polyphase analysis of the newest granule of a channel (11172-3 C.1.3): 18 times the 32 newest samples, the
// window over the 512 last, summed in 64 values and matrixed into 32 subband samples
procedure TPasLLMAudioMP3Encoder.AnalyzeSubbands(const aChannel,aSlot:TPasLLMInt32);
var Slot,Index,Phase,Subband,Newest:TPasLLMInt32;
    Sum:TPasLLMDouble;
    Windowed:array[0..63] of TPasLLMDouble;
    Folded,Output:TPasLLMAudioMP3DCTValues;
    Input:PPasLLMAudioMP3EncoderInput;
    Target:PPasLLMAudioMP3EncoderSubbandSamples;
begin
 Input:=@fInput[aChannel];
 Target:=@fSubbands[aChannel][aSlot];
 for Slot:=0 to 17 do begin

  // The window: X[i] is the sample i before the newest
  Newest:=(1152+(Slot*32))+31;
  for Index:=0 to 63 do begin
   Sum:=0.0;
   for Phase:=0 to 7 do begin
    Sum:=Sum+(AnalysisWindow[Index+(Phase*64)]*Input^[Newest-(Index+(Phase*64))]);
   end;
   Windowed[Index]:=Sum;
  end;

  // The matrixing, S[k] = sum of cos((2k+1)(i-16)pi/64)*Y[i]: as the cosine is even in a = i-16 and turns its sign
  // from a to 64-a, folded to 32 values a and through a DCT-III of 32
  Folded[0]:=Windowed[16];
  for Index:=1 to 16 do begin
   Folded[Index]:=Windowed[16+Index]+Windowed[16-Index];
  end;
  for Index:=17 to 31 do begin
   Folded[Index]:=Windowed[16+Index]-Windowed[80-Index];
  end;
  DCT3(@Folded,@Output,32);
  for Subband:=0 to 31 do begin
   Target^[Slot,Subband]:=Output[Subband];
  end;

 end;
end;

// The long model of a channel over the newest granule g, centered on its long window, whose middle the delay of the
// analysis puts at sample 576*g-241, with its limit against pre-echoes; and the attacks. The ratio of a band is that
// of the thresholds to the energies over the lines of the model within it, its threshold in the scale of the MDCT
// that sum taken into it
procedure TPasLLMAudioMP3Encoder.AnalyzeModels(const aChannel,aSlot:TPasLLMInt32);
var Band,Line:TPasLLMInt32;
    Analysis:PPasLLMAudioMP3EncoderAnalysis;
    Model:TPasLLMAudioPsychoacoustics;
    Energy,Threshold:TPasLLMDouble;
begin
 Analysis:=@fAnalyses[aSlot][aChannel];

 // 1024 samples around 576*g-241, which is index 1152-241 in the input of three granules
 Model:=fLongModels[aChannel];
 Model.Analyze(@fInput[aChannel][(1152-241)-512]);
 for Band:=0 to 21 do begin
  Energy:=0.0;
  Threshold:=0.0;
  for Line:=fLongFromLines[Band] to fLongToLines[Band]-1 do begin
   Energy:=Energy+Model.Energy[Line];
   Threshold:=Threshold+Model.Threshold[Line];
  end;
  if Energy>0.0 then begin
   Analysis^.LongRatio[Band]:=Threshold/Energy;
  end else begin
   Analysis^.LongRatio[Band]:=1.0;
  end;
  Analysis^.LongThreshold[Band]:=Threshold*fLongScales[Band];
 end;

 Analysis^.Attack:=DetectAttack(aChannel);
end;

// The short model of a channel over the granule g before the newest one, where it takes short blocks: 256 samples
// around 576*g-433+192*w for its windows w, which are those from index 15+192*w on in the input of three granules,
// the newest last. As it runs only where short blocks are taken, the model starts anew with each window: without the
// blocks before it predicts nothing and takes every partition for noise, as fits what short blocks are taken for,
// and it has no limit against pre-echoes, which windows as short as these need not
procedure TPasLLMAudioMP3Encoder.AnalyzeShort(const aChannel,aSlot:TPasLLMInt32);
var Band,Window,Line,Entry:TPasLLMInt32;
    Analysis:PPasLLMAudioMP3EncoderAnalysis;
    Model:TPasLLMAudioPsychoacoustics;
    Energy,Threshold:TPasLLMDouble;
begin
 Analysis:=@fAnalyses[aSlot][aChannel];
 Model:=fShortModels[aChannel];
 for Window:=0 to 2 do begin
  Model.Reset;
  Model.Analyze(@fInput[aChannel][15+(192*Window)]);
  for Band:=0 to 12 do begin
   Entry:=(Band*3)+Window;
   Energy:=0.0;
   Threshold:=0.0;
   for Line:=fShortFromLines[Band] to fShortToLines[Band]-1 do begin
    Energy:=Energy+Model.Energy[Line];
    Threshold:=Threshold+Model.Threshold[Line];
   end;
   if Energy>0.0 then begin
    Analysis^.ShortRatio[Entry]:=Threshold/Energy;
   end else begin
    Analysis^.ShortRatio[Entry]:=1.0;
   end;
   Analysis^.ShortThreshold[Entry]:=Threshold*fShortScales[Band];
  end;
 end;
end;

// The energies of the high-passed newest granule (the first difference of the samples) in its nine blocks of 64, each
// an attack where it jumps above the largest of the eight blocks before; whether the long window of the newest
// granule g holds one in the part where it would be heard before it, from 576*g-689 up to 576*g+335, the blocks
// 9*g-11 to 9*g+5
function TPasLLMAudioMP3Encoder.DetectAttack(const aChannel:TPasLLMInt32):boolean;
var Block,Index,Other:TPasLLMInt32;
    First:TPasLLMInt64;
    Energy,Difference,Largest:TPasLLMDouble;
    Input:PPasLLMAudioMP3EncoderInput;
begin
 Input:=@fInput[aChannel];
 First:=fArrived*9;
 for Block:=0 to 8 do begin
  Energy:=0.0;
  for Index:=1152+(Block*64) to ((1152+(Block*64))+64)-1 do begin
   Difference:=Input^[Index]-Input^[Index-1];
   Energy:=Energy+(Difference*Difference);
  end;
  Largest:=0.0;
  for Other:=1 to 8 do begin
   if ((First+Block)-Other)>=0 then begin
    Largest:=Max(Largest,fAttackEnergies[aChannel][((First+Block)-Other) and 63]);
   end;
  end;
  fAttackFlags[aChannel][(First+Block) and 63]:=(Energy>(MP3AttackRatio*Largest)) and (Energy>MP3AttackFloor);
  fAttackEnergies[aChannel][(First+Block) and 63]:=Energy;
 end;
 result:=false;
 for Other:=-11 to 5 do begin
  if ((First+Other)>=0) and fAttackFlags[aChannel][(First+Other) and 63] then begin
   result:=true;
   break;
  end;
 end;
end;

// The MDCT of the granule before the newest of a channel over its subband samples and those before, in the window of
// its block type, into the spectrum of aGranule in the order of the coding, through the lowpass
procedure TPasLLMAudioMP3Encoder.Transform(const aChannel,aBlockType:TPasLLMInt32;var aGranule:TPasLLMAudioMP3EncoderGranule);
var Subband,Index,Window,Line,Band,BandWidth,Position:TPasLLMInt32;
    Sum,Lower,Upper:TPasLLMDouble;
    Before,Current:PPasLLMAudioMP3EncoderSubbandSamples;
    Samples:array[0..35] of TPasLLMDouble;
    Folded:array[0..17] of TPasLLMDouble;
    Short:array[0..2,0..191] of TPasLLMDouble;
begin
 Before:=@fSubbands[aChannel][(fArrived+1) mod 3];
 Current:=@fSubbands[aChannel][(fArrived+2) mod 3];
 aGranule.BlockType:=aBlockType;
 for Subband:=0 to 31 do begin

  // The 36 samples, every odd one of an odd subband inverted against the inversion of its band
  for Index:=0 to 17 do begin
   Samples[Index]:=Before^[Index,Subband];
   Samples[18+Index]:=Current^[Index,Subband];
  end;
  if (Subband and 1)<>0 then begin
   Index:=1;
   while Index<36 do begin
    Samples[Index]:=-Samples[Index];
    inc(Index,2);
   end;
  end;

  if aBlockType<>2 then begin

   // A long block: windowed, folded to 18 and through the DCT-IV
   for Index:=0 to 35 do begin
    Samples[Index]:=Samples[Index]*LongWindows[aBlockType,Index];
   end;
   for Index:=0 to 8 do begin
    Folded[Index]:=(-Samples[26-Index])-Samples[27+Index];
   end;
   for Index:=9 to 17 do begin
    Folded[Index]:=Samples[Index-9]-Samples[26-Index];
   end;
   for Line:=0 to 17 do begin
    Sum:=0.0;
    for Index:=0 to 17 do begin
     Sum:=Sum+(Transform18[Line,Index]*Folded[Index]);
    end;
    aGranule.Spectrum[(Subband*18)+Line]:=Sum;
   end;

  end else begin

   // Three short blocks over the samples 6 to 17, 12 to 23 and 18 to 29
   for Window:=0 to 2 do begin
    Position:=6+(6*Window);
    for Index:=0 to 2 do begin
     Folded[Index]:=(-(Samples[(Position+8)-Index]*ShortWindow[8-Index]))-(Samples[(Position+9)+Index]*ShortWindow[9+Index]);
    end;
    for Index:=3 to 5 do begin
     Folded[Index]:=(Samples[(Position+Index)-3]*ShortWindow[Index-3])-(Samples[(Position+8)-Index]*ShortWindow[8-Index]);
    end;
    for Line:=0 to 5 do begin
     Sum:=0.0;
     for Index:=0 to 5 do begin
      Sum:=Sum+(Transform6[Line,Index]*Folded[Index]);
     end;
     Short[Window][(Subband*6)+Line]:=Sum;
    end;
   end;

  end;
 end;

 if aBlockType<>2 then begin

  // The alias reduction of the encoder across each boundary of the subbands, the inverse of the decoder's
  for Subband:=1 to 31 do begin
   for Index:=0 to 7 do begin
    Lower:=aGranule.Spectrum[((Subband*18)-1)-Index];
    Upper:=aGranule.Spectrum[(Subband*18)+Index];
    aGranule.Spectrum[((Subband*18)-1)-Index]:=(Lower*AliasCS[Index])+(Upper*AliasCA[Index]);
    aGranule.Spectrum[(Subband*18)+Index]:=(Upper*AliasCS[Index])-(Lower*AliasCA[Index]);
   end;
  end;
  for Line:=0 to MP3Lines-1 do begin
   aGranule.Spectrum[Line]:=aGranule.Spectrum[Line]*fLongLowpass[Line];
  end;
  aGranule.Entries:=22;
  for Band:=0 to 22 do begin
   aGranule.Edges[Band]:=fLongEdges[Band];
  end;

 end else begin

  // The order of the coding: band by band, in each band the lines of window 0, then 1, then 2
  Position:=0;
  for Band:=0 to 12 do begin
   BandWidth:=fShortEdges[Band+1]-fShortEdges[Band];
   for Window:=0 to 2 do begin
    for Index:=0 to BandWidth-1 do begin
     aGranule.Spectrum[Position]:=Short[Window][fShortEdges[Band]+Index]*fShortLowpass[Position];
     inc(Position);
    end;
   end;
  end;
  aGranule.Entries:=39;
  aGranule.Edges:=fShortCodedEdges;

 end;
end;

// The energy of each entry, and the noise it may carry: the ratio of the model, at most that of the least distance
// below the energy, times the energy; but no more than MP3ThresholdMargin times the threshold of the model itself
// (where the transform holds more energy than the model saw, as a window that reaches into an attack does, the noise
// of the window would else be heard before it), and at least the threshold in quiet
procedure TPasLLMAudioMP3Encoder.PrepareGranule(const aAnalysis:TPasLLMAudioMP3EncoderAnalysis;var aGranule:TPasLLMAudioMP3EncoderGranule);
var Entry,Line:TPasLLMInt32;
    Energy:TPasLLMDouble;
begin
 for Entry:=0 to aGranule.Entries-1 do begin
  Energy:=0.0;
  for Line:=aGranule.Edges[Entry] to aGranule.Edges[Entry+1]-1 do begin
   Energy:=Energy+sqr(aGranule.Spectrum[Line]);
  end;
  aGranule.Energy[Entry]:=Energy;
  if aGranule.BlockType=2 then begin
   aGranule.Allowed[Entry]:=Max(Min(Min(aAnalysis.ShortRatio[Entry],fShortMinimumRatio[Entry])*Energy,aAnalysis.ShortThreshold[Entry]*MP3ThresholdMargin),fShortQuiet[Entry]);
  end else begin
   aGranule.Allowed[Entry]:=Max(Min(Min(aAnalysis.LongRatio[Entry],fLongMinimumRatio[Entry])*Energy,aAnalysis.LongThreshold[Entry]*MP3ThresholdMargin),fLongQuiet[Entry]);
  end;
 end;
end;

// A new granule of input: its subband samples, what the models say of it, its attacks. Then the granule before it:
// its block type now that it is known whether the new one wants short blocks, its MDCT, and the frame where it
// completes one
procedure TPasLLMAudioMP3Encoder.GranuleArrived;
var Channel,Slot,Previous,Before,Granule:TPasLLMInt32;
    WantShort,WantedShort:boolean;
begin
 Slot:=fArrived mod 3;

 // The new granule
 WantShort:=false;
 for Channel:=0 to fChannels-1 do begin
  AnalyzeSubbands(Channel,Slot);
  AnalyzeModels(Channel,Slot);
  if fAnalyses[Slot][Channel].Attack then begin
   WantShort:=true;
  end;
 end;
 fWantShort[Slot]:=WantShort;

 // The one before: short where it wants to be or where the one before it starts short blocks; a start block where
 // the new one wants short blocks (short itself where the one before it is short, as it cannot stop and start at
 // once); a stop block after short ones; else normal
 if fArrived>=1 then begin
  Previous:=(fArrived+2) mod 3;
  Before:=(fArrived+1) mod 3;
  WantedShort:=fWantShort[Previous];
  if WantedShort or (fBlockTypes[Before]=1) then begin
   fBlockTypes[Previous]:=2;
  end else if WantShort then begin
   if fBlockTypes[Before]=2 then begin
    fBlockTypes[Previous]:=2;
   end else begin
    fBlockTypes[Previous]:=1;
   end;
  end else if fBlockTypes[Before]=2 then begin
   fBlockTypes[Previous]:=3;
  end else begin
   fBlockTypes[Previous]:=0;
  end;
  Granule:=(fArrived-1) mod fGranules;
  for Channel:=0 to fChannels-1 do begin
   Transform(Channel,fBlockTypes[Previous],fFrame[Granule][Channel]);
   if fBlockTypes[Previous]=2 then begin
    AnalyzeShort(Channel,Previous);
   end;
   PrepareGranule(fAnalyses[Previous][Channel],fFrame[Granule][Channel]);
  end;
  if Granule=(fGranules-1) then begin
   EncodeFrame;
  end;
 end;

 // The input moves on by a granule
 for Channel:=0 to fChannels-1 do begin
  Move(fInput[Channel][MP3Lines],fInput[Channel][0],1152*SizeOf(TPasLLMDouble));
 end;
 inc(fArrived);
end;

// Left and right, or mid and side, for the frame: the one whose perceptual entropy, estimated from the energies of
// the entries over the noise they may carry, is lower; mid and side carry the lower of the noises of left and right
procedure TPasLLMAudioMP3Encoder.ChooseStereo;
var Granule,Entry,Line,BandWidth:TPasLLMInt32;
    Left,Right:PPasLLMAudioMP3EncoderGranule;
    EntropyLeftRight,EntropyMidSide,Mid,Side,MidEnergy,SideEnergy,Lowest:TPasLLMDouble;

 function EntropyOf(const aEnergy,aAllowed:TPasLLMDouble):TPasLLMDouble;
 begin
  if aEnergy>aAllowed then begin
   result:=(BandWidth*0.5)*Log2(aEnergy/aAllowed);
  end else begin
   result:=0.0;
  end;
 end;

begin
 EntropyLeftRight:=0.0;
 EntropyMidSide:=0.0;
 for Granule:=0 to fGranules-1 do begin
  Left:=@fFrame[Granule][0];
  Right:=@fFrame[Granule][1];
  for Entry:=0 to Left^.Entries-1 do begin
   MidEnergy:=0.0;
   SideEnergy:=0.0;
   for Line:=Left^.Edges[Entry] to Left^.Edges[Entry+1]-1 do begin
    Mid:=Left^.Spectrum[Line]+Right^.Spectrum[Line];
    Side:=Left^.Spectrum[Line]-Right^.Spectrum[Line];
    MidEnergy:=MidEnergy+(Mid*Mid);
    SideEnergy:=SideEnergy+(Side*Side);
   end;
   BandWidth:=Left^.Edges[Entry+1]-Left^.Edges[Entry];
   Lowest:=Min(Left^.Allowed[Entry],Right^.Allowed[Entry]);
   EntropyLeftRight:=(EntropyLeftRight+EntropyOf(Left^.Energy[Entry],Left^.Allowed[Entry]))+EntropyOf(Right^.Energy[Entry],Right^.Allowed[Entry]);
   EntropyMidSide:=(EntropyMidSide+EntropyOf(MidEnergy*0.5,Lowest))+EntropyOf(SideEnergy*0.5,Lowest);
  end;
 end;
 fMidSide:=EntropyMidSide<EntropyLeftRight;

 // Into mid and side
 if fMidSide then begin
  for Granule:=0 to fGranules-1 do begin
   Left:=@fFrame[Granule][0];
   Right:=@fFrame[Granule][1];
   for Line:=0 to MP3Lines-1 do begin
    Mid:=(Left^.Spectrum[Line]+Right^.Spectrum[Line])*MP3OneOverSquareRoot2;
    Side:=(Left^.Spectrum[Line]-Right^.Spectrum[Line])*MP3OneOverSquareRoot2;
    Left^.Spectrum[Line]:=Mid;
    Right^.Spectrum[Line]:=Side;
   end;
   for Entry:=0 to Left^.Entries-1 do begin
    Lowest:=Min(Left^.Allowed[Entry],Right^.Allowed[Entry]);
    Left^.Allowed[Entry]:=Lowest;
    Right^.Allowed[Entry]:=Lowest;
    MidEnergy:=0.0;
    SideEnergy:=0.0;
    for Line:=Left^.Edges[Entry] to Left^.Edges[Entry+1]-1 do begin
     MidEnergy:=MidEnergy+sqr(Left^.Spectrum[Line]);
     SideEnergy:=SideEnergy+sqr(Right^.Spectrum[Line]);
    end;
    Left^.Energy[Entry]:=MidEnergy;
    Right^.Energy[Entry]:=SideEnergy;
   end;
  end;
 end;
end;

// What the searches of a granule start from: the magnitudes, these to the power of 3/4, and per entry the largest of
// them, the finest step at which they stay within 8206 and the coarsest at which they are all 0
procedure TPasLLMAudioMP3Encoder.PrepareQuantization(var aGranule:TPasLLMAudioMP3EncoderGranule);
var Entry,Line,Exponent:TPasLLMInt32;
    Peak:TPasLLMDouble;
begin
 for Line:=0 to MP3Lines-1 do begin
  aGranule.Magnitude[Line]:=abs(aGranule.Spectrum[Line]);
  aGranule.Magnitude34[Line]:=sqrt(aGranule.Magnitude[Line]*sqrt(aGranule.Magnitude[Line]));
 end;
 for Entry:=0 to aGranule.Entries-1 do begin
  Peak:=0.0;
  aGranule.RootSum[Entry]:=0.0;
  for Line:=aGranule.Edges[Entry] to aGranule.Edges[Entry+1]-1 do begin
   Peak:=Max(Peak,aGranule.Magnitude34[Line]);
   aGranule.RootSum[Entry]:=aGranule.RootSum[Entry]+sqrt(aGranule.Magnitude[Line]);
  end;
  aGranule.Peak34[Entry]:=Peak;
  if Peak>0.0 then begin

   // The finest: Peak*2^(-3e/16)+rounding below 8207
   Exponent:=Min(Max(Floor(MP3SixteenThirds*Log2(Peak/(MP3LargestValue+0.5))),MP3ExponentMinimum),MP3ExponentMaximum);
   while (Exponent<MP3ExponentMaximum) and (((Peak*QuantizeScales[Exponent])+MP3Rounding)>=(MP3LargestValue+1)) do begin
    inc(Exponent);
   end;
   while (Exponent>MP3ExponentMinimum) and (((Peak*QuantizeScales[Exponent-1])+MP3Rounding)<(MP3LargestValue+1)) do begin
    dec(Exponent);
   end;
   aGranule.Lowest[Entry]:=Exponent;

   // The coarsest: Peak*2^(-3e/16)+rounding below 1
   Exponent:=Min(Max(Floor(MP3SixteenThirds*Log2(Peak/(1.0-MP3Rounding))),MP3ExponentMinimum),MP3ExponentMaximum);
   while (Exponent<MP3ExponentMaximum) and (((Peak*QuantizeScales[Exponent])+MP3Rounding)>=1.0) do begin
    inc(Exponent);
   end;
   while (Exponent>MP3ExponentMinimum) and (((Peak*QuantizeScales[Exponent-1])+MP3Rounding)<1.0) do begin
    dec(Exponent);
   end;
   aGranule.Highest[Entry]:=Max(Exponent,aGranule.Lowest[Entry]+1);

  end else begin
   aGranule.Lowest[Entry]:=0;
   aGranule.Highest[Entry]:=1;
  end;
  aGranule.Previous[Entry]:=MP3ExponentMinimum-1;
  aGranule.Silent[Entry]:=true;
 end;

 // No search made yet: the least offset the lowest, no noise known
 aGranule.MinimumOffset:=MP3OffsetLowest;
 for Entry:=0 to aGranule.Entries-1 do begin
  for Line:=0 to length(aGranule.NoiseCache[0])-1 do begin
   aGranule.NoiseCache[Entry,Line]:=-1.0;
  end;
 end;
end;

// The noise of an entry quantized with quarter step aExponent, kept for the searches after it
function TPasLLMAudioMP3Encoder.BandNoise(var aGranule:TPasLLMAudioMP3EncoderGranule;const aEntry,aExponent:TPasLLMInt32):TPasLLMDouble;
var Line,Value,Index:TPasLLMInt32;
    Scale,Gain,Quantized,Difference,Other:TPasLLMDouble;
begin
 Index:=aExponent-aGranule.Lowest[aEntry];
 if (Index>=0) and (Index<length(aGranule.NoiseCache[0])) then begin
  result:=aGranule.NoiseCache[aEntry,Index];
  if result>=0.0 then begin
   exit;
  end;
 end;
 Scale:=QuantizeScales[aExponent];
 Gain:=DequantizeGains[aExponent];
 result:=0.0;
 if (aExponent>=aGranule.Lowest[aEntry]) and (((aGranule.Peak34[aEntry]*Scale)+MP3Rounding)<(MP3LargestValue+1)) then begin

  // No value beyond the largest at this step (as at every step from the finest of the entry on, unless its values
  // lie beyond the largest even at the coarsest step the tables reach): two sums side by side, the band having an even
  // width
  Other:=0.0;
  Line:=aGranule.Edges[aEntry];
  while Line<aGranule.Edges[aEntry+1] do begin
   Difference:=aGranule.Magnitude[Line]-(Power43[trunc((aGranule.Magnitude34[Line]*Scale)+MP3Rounding)]*Gain);
   result:=result+(Difference*Difference);
   Difference:=aGranule.Magnitude[Line+1]-(Power43[trunc((aGranule.Magnitude34[Line+1]*Scale)+MP3Rounding)]*Gain);
   Other:=Other+(Difference*Difference);
   inc(Line,2);
  end;
  result:=result+Other;

 end else begin

  // Finer than the finest step of the entry: values beyond the largest held to it
  for Line:=aGranule.Edges[aEntry] to aGranule.Edges[aEntry+1]-1 do begin
   Quantized:=(aGranule.Magnitude34[Line]*Scale)+MP3Rounding;
   if Quantized>=MP3LargestValue then begin
    Value:=MP3LargestValue;
   end else begin
    Value:=trunc(Quantized);
   end;
   Difference:=aGranule.Magnitude[Line]-(Power43[Value]*Gain);
   result:=result+(Difference*Difference);
  end;
 end;
 if (Index>=0) and (Index<length(aGranule.NoiseCache[0])) then begin
  aGranule.NoiseCache[aEntry,Index]:=result;
 end;
end;

// The coarsest quarter step at which the noise of an entry stays within aTarget, found between the finest it may
// take and the coarsest, which silences it and so is too coarse; searched outwards from where the search before
// ended, then halved. The first search of a frame starts where the noise of a quantizer whose steps are even about
// each value would reach the target: a step of (4/3)*x^(1/4)*g^(3/4) about a magnitude x at the gain g, its noise the
// square of that over 12, (4/27)*g^(3/2) times the sum of the square roots
function TPasLLMAudioMP3Encoder.TargetExponent(var aGranule:TPasLLMAudioMP3EncoderGranule;const aEntry:TPasLLMInt32;const aTarget:TPasLLMDouble):TPasLLMInt32;
var Lower,Upper,Middle,Step,Start:TPasLLMInt32;
begin
 Lower:=aGranule.Lowest[aEntry];
 Upper:=aGranule.Highest[aEntry];
 if BandNoise(aGranule,aEntry,Lower)>aTarget then begin
  result:=Lower;
  aGranule.Previous[aEntry]:=Lower;
  exit;
 end;

 // From the last result outwards, doubling the step
 Start:=aGranule.Previous[aEntry];
 if (Start<Lower) and (aGranule.RootSum[aEntry]>0.0) and (aTarget>0.0) then begin
  Start:=Min(Max(round(MP3EightThirds*Log2((27.0*aTarget)/(4.0*aGranule.RootSum[aEntry]))),Lower+1),Upper-1);
 end;
 if (Start>Lower) and (Start<Upper) then begin
  if BandNoise(aGranule,aEntry,Start)<=aTarget then begin
   Lower:=Start;
   Step:=1;
   while (Lower+Step)<Upper do begin
    if BandNoise(aGranule,aEntry,Lower+Step)<=aTarget then begin
     Lower:=Lower+Step;
     Step:=Step*2;
    end else begin
     Upper:=Lower+Step;
     break;
    end;
   end;
  end else begin
   Upper:=Start;
   Step:=1;
   while (Upper-Step)>Lower do begin
    if BandNoise(aGranule,aEntry,Upper-Step)>aTarget then begin
     Upper:=Upper-Step;
     Step:=Step*2;
    end else begin
     Lower:=Upper-Step;
     break;
    end;
   end;
  end;
 end;

 // Halved down to one step
 while (Upper-Lower)>1 do begin
  Middle:=(Lower+Upper) div 2;
  if BandNoise(aGranule,aEntry,Middle)<=aTarget then begin
   Lower:=Middle;
  end else begin
   Upper:=Middle;
  end;
 end;
 result:=Lower;
 aGranule.Previous[aEntry]:=Lower;
end;

// The global gain and the scalefactors of a long block from the steps its entries want: the gain at most the coarsest
// of them, but no coarser than the scalefactors of every band can bring down to its step (the topmost band, which has
// no scalefactor, to within MP3TopBandSlack of it), and no finer than the finest step at which a band stays within
// the largest value. Each band brought down by its scalefactor to its step or just below. Of the gains down to
// MP3GainSearch steps finer, and of scalefac_scale 0 or 1 and preflag on or off, the choice that costs least: a step
// finer than needed counted by MP3ExcessWeight per line, one coarser as far more, the bits of the scalefactors besides
procedure TPasLLMAudioMP3Encoder.FitLong(var aGranule:TPasLLMAudioMP3EncoderGranule);
var Band,Option,Gain,Base,Step,Need,Scalefactor,Pretab,Limit,Exponent,Largest1,Largest2,BestOption,BestGain,Reach,
    FloorExponent,Shift:TPasLLMInt32;
    HasBase,Pre,Valid:boolean;
    Cost,BestCost:TPasLLMDouble;
    Scalefactors,Exponents,BestScalefactors,BestExponents:TPasLLMAudioMP3EncoderBandIntegers;
begin

 // The coarsest step of the bands, as far as the others reach it
 HasBase:=false;
 Base:=MP3ExponentMinimum;
 Reach:=MP3ExponentMaximum;
 FloorExponent:=MP3ExponentMinimum;
 for Band:=0 to 20 do begin
  if not aGranule.Silent[Band] then begin
   Base:=Max(Base,aGranule.Target[Band]);
   if Band<=10 then begin
    Reach:=Min(Reach,aGranule.Target[Band]+(4*15));
   end else if fMPEG1 then begin
    Reach:=Min(Reach,aGranule.Target[Band]+(4*(7+PasLLMAudioMPEGLayer3Pretab[Band-11])));
   end else begin
    Reach:=Min(Reach,aGranule.Target[Band]+(4*7));
   end;
   FloorExponent:=Max(FloorExponent,aGranule.Lowest[Band]);
   HasBase:=true;
  end;
 end;
 if not aGranule.Silent[21] then begin
  if HasBase then begin
   Reach:=Min(Reach,aGranule.Target[21]+MP3TopBandSlack);
  end else begin
   Base:=aGranule.Target[21];
  end;
  FloorExponent:=Max(FloorExponent,aGranule.Lowest[21]);
 end;
 Base:=Min(Max(Max(Min(Base,Reach),FloorExponent)+210,0),255)-210;

 // The gains and the four choices
 BestCost:=Infinity;
 BestOption:=0;
 BestGain:=Base;
 FillChar(Scalefactors,SizeOf(Scalefactors),#0);
 FillChar(Exponents,SizeOf(Exponents),#0);
 FillChar(BestScalefactors,SizeOf(BestScalefactors),#0);
 FillChar(BestExponents,SizeOf(BestExponents),#0);
 for Shift:=0 to (MP3GainSearch*4)-1 do begin
  Gain:=Base-(Shift shr 2);
  Option:=Shift and 3;
  if ((Gain<FloorExponent) and (Shift>=4)) or ((Gain+210)<0) then begin
   break;
  end;
  Step:=2 shl (Option shr 1);
  Pre:=(Option and 1)<>0;
  Cost:=0.0;
  Valid:=true;
  Largest1:=0;
  Largest2:=0;
  if (not aGranule.Silent[21]) and (aGranule.Target[21]>Gain) then begin
   Cost:=Cost+(((aGranule.Target[21]-Gain)*(aGranule.Edges[22]-aGranule.Edges[21]))*MP3ExcessWeight);
  end;
  for Band:=0 to 20 do begin
   if aGranule.Silent[Band] then begin
    Scalefactors[Band]:=0;
    Exponents[Band]:=Gain;
    continue;
   end;
   if Pre and (Band>=11) then begin
    Pretab:=PasLLMAudioMPEGLayer3Pretab[Band-11];
   end else begin
    Pretab:=0;
   end;
   if Pre and (not fMPEG1) then begin
    if Band<=10 then begin
     Limit:=7;
    end else begin
     Limit:=3;
    end;
   end else begin
    if Band<=10 then begin
     Limit:=15;
    end else begin
     Limit:=7;
    end;
   end;
   Need:=Gain-aGranule.Target[Band];
   if Need<=0 then begin
    Scalefactor:=0;
   end else begin
    Scalefactor:=((Need+Step)-1) div Step;
   end;
   Scalefactor:=Max(Scalefactor-Pretab,0);
   if Scalefactor>Limit then begin
    Cost:=Cost+(((Scalefactor-Limit)*Step)*1000.0);
    Scalefactor:=Limit;
   end;
   Exponent:=Gain-(Step*(Scalefactor+Pretab));
   while (Exponent<aGranule.Lowest[Band]) and (Scalefactor>0) do begin
    dec(Scalefactor);
    Exponent:=Gain-(Step*(Scalefactor+Pretab));
   end;
   if Exponent<aGranule.Lowest[Band] then begin
    Valid:=false;
    break;
   end;
   if aGranule.Target[Band]>Exponent then begin
    Cost:=Cost+(((aGranule.Target[Band]-Exponent)*(aGranule.Edges[Band+1]-aGranule.Edges[Band]))*MP3ExcessWeight);
   end else if aGranule.Target[Band]<Exponent then begin
    Cost:=Cost+((Exponent-aGranule.Target[Band])*1000.0);
   end;
   Scalefactors[Band]:=Scalefactor;
   Exponents[Band]:=Exponent;
   if Band<=10 then begin
    Largest1:=Max(Largest1,Scalefactor);
   end else begin
    Largest2:=Max(Largest2,Scalefactor);
   end;
  end;
  if not Valid then begin
   continue;
  end;
  Cost:=(Cost+(11*BitsOf(Largest1)))+(10*BitsOf(Largest2));
  if Cost<BestCost then begin
   BestCost:=Cost;
   BestOption:=Option;
   BestGain:=Gain;
   BestScalefactors:=Scalefactors;
   BestExponents:=Exponents;
  end;
 end;

 aGranule.GlobalGain:=BestGain+210;
 aGranule.ScalefacScale:=BestOption shr 1;
 aGranule.Preflag:=(BestOption and 1)<>0;
 aGranule.Scalefactors:=BestScalefactors;
 aGranule.Exponents:=BestExponents;
 aGranule.Scalefactors[21]:=0;
 aGranule.Exponents[21]:=BestGain;
 aGranule.SubblockGain[0]:=0;
 aGranule.SubblockGain[1]:=0;
 aGranule.SubblockGain[2]:=0;
 QuantizeEntries(aGranule);
end;

// The same for a short block: the global gain at most the coarsest step of all windows, the gain of each window
// bringing it down in steps of 8 towards its own coarsest, the scalefactors each band to its step
procedure TPasLLMAudioMP3Encoder.FitShort(var aGranule:TPasLLMAudioMP3EncoderGranule);
var Band,Window,Entry,Option,Gain,Base,Step,Need,Scalefactor,Limit,Exponent,WindowGain,BestOption,BestGain,Reach,
    FloorExponent,Choice,Largest1,Largest2:TPasLLMInt32;
    HasBase,Valid:boolean;
    Cost,BestCost:TPasLLMDouble;
    WindowBase:array[0..2] of TPasLLMInt32;
    WindowHas:array[0..2] of boolean;
    WindowGains,BestWindowGains:TPasLLMAudioMP3EncoderWindowGains;
    Scalefactors,Exponents,BestScalefactors,BestExponents:TPasLLMAudioMP3EncoderBandIntegers;
begin

 // The coarsest step of each window as far as the scalefactors of its other bands reach it and no finer than any of
 // them may be, and the coarsest of all
 HasBase:=false;
 Base:=MP3ExponentMinimum;
 for Window:=0 to 2 do begin
  WindowHas[Window]:=false;
  WindowBase[Window]:=MP3ExponentMinimum;
  Reach:=MP3ExponentMaximum;
  FloorExponent:=MP3ExponentMinimum;
  for Band:=0 to 11 do begin
   Entry:=(Band*3)+Window;
   if not aGranule.Silent[Entry] then begin
    WindowBase[Window]:=Max(WindowBase[Window],aGranule.Target[Entry]);
    if Band<=5 then begin
     Reach:=Min(Reach,aGranule.Target[Entry]+(4*15));
    end else begin
     Reach:=Min(Reach,aGranule.Target[Entry]+(4*7));
    end;
    FloorExponent:=Max(FloorExponent,aGranule.Lowest[Entry]);
    WindowHas[Window]:=true;
   end;
  end;
  Entry:=36+Window;
  if not aGranule.Silent[Entry] then begin
   if WindowHas[Window] then begin
    Reach:=Min(Reach,aGranule.Target[Entry]+MP3TopBandSlack);
   end else begin
    WindowBase[Window]:=aGranule.Target[Entry];
   end;
   FloorExponent:=Max(FloorExponent,aGranule.Lowest[Entry]);
   WindowHas[Window]:=true;
  end;
  WindowBase[Window]:=Max(Min(WindowBase[Window],Reach),FloorExponent);
  if WindowHas[Window] then begin
   Base:=Max(Base,WindowBase[Window]);
   HasBase:=true;
  end;
 end;
 if not HasBase then begin
  Base:=0;
 end;
 Base:=Min(Max(Base+210,0),255)-210;

 // Of the gains down to MP3GainSearch steps finer, the gains of the windows that bring each to its own coarsest or
 // one step of 8 short of it, and scalefac_scale 0 or 1, the choice that costs least, counted as for long blocks;
 // the topmost band, without a scalefactor, coarser than its step beyond MP3TopBandSlack as far more
 BestCost:=Infinity;
 BestOption:=0;
 BestGain:=Base;
 BestWindowGains[0]:=0;
 BestWindowGains[1]:=0;
 BestWindowGains[2]:=0;
 FillChar(Scalefactors,SizeOf(Scalefactors),#0);
 FillChar(Exponents,SizeOf(Exponents),#0);
 FillChar(BestScalefactors,SizeOf(BestScalefactors),#0);
 FillChar(BestExponents,SizeOf(BestExponents),#0);
 for Choice:=0 to (MP3GainSearch*16)-1 do begin
  Gain:=Base-(Choice shr 4);
  Option:=(Choice shr 3) and 1;
  if (Gain+210)<0 then begin
   break;
  end;
  for Window:=0 to 2 do begin
   if WindowHas[Window] and (Gain>WindowBase[Window]) then begin
    WindowGains[Window]:=Min((Gain-WindowBase[Window]) div 8,7);
   end else begin
    WindowGains[Window]:=0;
   end;
   if ((Choice shr Window) and 1)<>0 then begin
    if WindowGains[Window]=0 then begin
     WindowGains[Window]:=-1;
    end else begin
     dec(WindowGains[Window]);
    end;
   end;
  end;
  if (WindowGains[0]<0) or (WindowGains[1]<0) or (WindowGains[2]<0) then begin
   continue;
  end;
  Step:=2 shl Option;
  Cost:=0.0;
  Valid:=true;
  Largest1:=0;
  Largest2:=0;
  for Entry:=0 to 38 do begin
   Band:=Entry div 3;
   Window:=Entry mod 3;
   WindowGain:=Gain-(8*WindowGains[Window]);
   if aGranule.Silent[Entry] then begin
    Scalefactors[Entry]:=0;
    Exponents[Entry]:=WindowGain;
    continue;
   end;
   if Band=12 then begin
    Scalefactor:=0;
    Exponent:=WindowGain;
    if (Exponent-aGranule.Target[Entry])>MP3TopBandSlack then begin
     Cost:=Cost+(((Exponent-aGranule.Target[Entry])-MP3TopBandSlack)*1000.0);
    end;
   end else begin
    if Band<=5 then begin
     Limit:=15;
    end else begin
     Limit:=7;
    end;
    Need:=WindowGain-aGranule.Target[Entry];
    if Need<=0 then begin
     Scalefactor:=0;
    end else begin
     Scalefactor:=((Need+Step)-1) div Step;
    end;
    if Scalefactor>Limit then begin
     Cost:=Cost+(((Scalefactor-Limit)*Step)*1000.0);
     Scalefactor:=Limit;
    end;
    Exponent:=WindowGain-(Step*Scalefactor);
    while (Exponent<aGranule.Lowest[Entry]) and (Scalefactor>0) do begin
     dec(Scalefactor);
     Exponent:=WindowGain-(Step*Scalefactor);
    end;
    if aGranule.Target[Entry]<Exponent then begin
     Cost:=Cost+((Exponent-aGranule.Target[Entry])*1000.0);
    end;
    if Band<=5 then begin
     Largest1:=Max(Largest1,Scalefactor);
    end else begin
     Largest2:=Max(Largest2,Scalefactor);
    end;
   end;
   if Exponent<aGranule.Lowest[Entry] then begin
    Valid:=false;
    break;
   end;
   if aGranule.Target[Entry]>Exponent then begin
    Cost:=Cost+(((aGranule.Target[Entry]-Exponent)*(aGranule.Edges[Entry+1]-aGranule.Edges[Entry]))*MP3ExcessWeight);
   end;
   Scalefactors[Entry]:=Scalefactor;
   Exponents[Entry]:=Exponent;
  end;
  if not Valid then begin
   continue;
  end;
  Cost:=Cost+(18*(BitsOf(Largest1)+BitsOf(Largest2)));
  if Cost<BestCost then begin
   BestCost:=Cost;
   BestOption:=Option;
   BestGain:=Gain;
   BestWindowGains:=WindowGains;
   BestScalefactors:=Scalefactors;
   BestExponents:=Exponents;
  end;
 end;

 aGranule.GlobalGain:=BestGain+210;
 aGranule.SubblockGain:=BestWindowGains;
 aGranule.ScalefacScale:=BestOption;
 aGranule.Preflag:=false;
 aGranule.Scalefactors:=BestScalefactors;
 aGranule.Exponents:=BestExponents;
 QuantizeEntries(aGranule);
end;

// Every entry quantized with its step; the silent ones nought
procedure TPasLLMAudioMP3Encoder.QuantizeEntries(var aGranule:TPasLLMAudioMP3EncoderGranule);
var Entry,Line,Exponent:TPasLLMInt32;
    Scale,Quantized:TPasLLMDouble;
begin
 for Entry:=0 to aGranule.Entries-1 do begin
  if aGranule.Silent[Entry] then begin
   for Line:=aGranule.Edges[Entry] to aGranule.Edges[Entry+1]-1 do begin
    aGranule.Quantized[Line]:=0;
   end;
  end else begin
   Exponent:=Min(Max(aGranule.Exponents[Entry],MP3ExponentMinimum),MP3ExponentMaximum);
   Scale:=QuantizeScales[Exponent];
   for Line:=aGranule.Edges[Entry] to aGranule.Edges[Entry+1]-1 do begin
    Quantized:=(aGranule.Magnitude34[Line]*Scale)+MP3Rounding;
    if Quantized>=MP3LargestValue then begin
     aGranule.Quantized[Line]:=MP3LargestValue;
    end else begin
     aGranule.Quantized[Line]:=trunc(Quantized);
    end;
   end;
  end;
 end;
end;

// The bits of the scalefactors, and the scalefac_compress that takes the fewest. MPEG-1: slen1 and slen2 for the
// bands 0 to 10 and 11 to 20 (short: 0 to 5 and 6 to 11), the groups aSCFSI says granule 1 takes over from granule 0
// not counted. MPEG-2: the four partitions of one of the three ranges, the third the one of preflag
function TPasLLMAudioMP3Encoder.ScalefactorBits(var aGranule:TPasLLMAudioMP3EncoderGranule;const aSCFSI:TPasLLMInt32):TPasLLMInt32;
var Group,Band,Entry,Index,Largest1,Largest2,Count1,Count2,Slen1,Slen2,Bits,Row,FirstRow,LastRow,Kind,Partition,
    Largest,Need:TPasLLMInt32;
    Lengths:TPasLLMAudioMP3EncoderLengths;
    Valid:boolean;
begin
 result:=0;
 if fMPEG1 then begin

  Largest1:=0;
  Largest2:=0;
  if aGranule.BlockType=2 then begin
   for Entry:=0 to 17 do begin
    Largest1:=Max(Largest1,aGranule.Scalefactors[Entry]);
   end;
   for Entry:=18 to 35 do begin
    Largest2:=Max(Largest2,aGranule.Scalefactors[Entry]);
   end;
   Count1:=18;
   Count2:=18;
  end else begin
   Count1:=0;
   Count2:=0;
   for Group:=0 to 3 do begin
    if (aSCFSI and (8 shr Group))=0 then begin
     for Band:=MP3GroupFirst[Group] to MP3GroupFirst[Group+1]-1 do begin
      if Group<2 then begin
       Largest1:=Max(Largest1,aGranule.Scalefactors[Band]);
       inc(Count1);
      end else begin
       Largest2:=Max(Largest2,aGranule.Scalefactors[Band]);
       inc(Count2);
      end;
     end;
    end;
   end;
  end;
  result:=high(TPasLLMInt32);
  aGranule.ScalefacCompress:=15;
  for Index:=0 to 15 do begin
   Slen1:=PasLLMAudioMPEGLayer3ScalefactorCompress[Index] shr 2;
   Slen2:=PasLLMAudioMPEGLayer3ScalefactorCompress[Index] and 3;
   if ((Count1=0) or (Slen1>=BitsOf(Largest1))) and ((Count2=0) or (Slen2>=BitsOf(Largest2))) then begin
    Bits:=(Count1*Slen1)+(Count2*Slen2);
    if Bits<result then begin
     result:=Bits;
     aGranule.ScalefacCompress:=Index;
     aGranule.Lengths[0]:=Slen1;
     aGranule.Lengths[1]:=Slen2;
     aGranule.Lengths[2]:=0;
     aGranule.Lengths[3]:=0;
    end;
   end;
  end;
  aGranule.ScalefacRow:=0;

 end else begin

  if aGranule.BlockType=2 then begin
   Kind:=1;
  end else begin
   Kind:=0;
  end;
  if aGranule.Preflag then begin
   FirstRow:=2;
   LastRow:=2;
  end else begin
   FirstRow:=0;
   LastRow:=1;
  end;
  result:=high(TPasLLMInt32);
  aGranule.ScalefacRow:=FirstRow;
  for Row:=FirstRow to LastRow do begin
   Entry:=0;
   Bits:=0;
   Valid:=true;
   for Partition:=0 to 3 do begin
    Largest:=0;
    for Index:=1 to MP3PartitionCounts[Row,Kind,Partition] do begin
     Largest:=Max(Largest,aGranule.Scalefactors[Entry]);
     inc(Entry);
    end;
    Need:=BitsOf(Largest);
    if Need>MP3PartitionLimits[Row,Partition] then begin
     Valid:=false;
    end;
    Lengths[Partition]:=Need;
    inc(Bits,MP3PartitionCounts[Row,Kind,Partition]*Need);
   end;
   if Valid and (Bits<result) then begin
    result:=Bits;
    aGranule.ScalefacRow:=Row;
    aGranule.Lengths:=Lengths;
   end;
  end;
  if result=high(TPasLLMInt32) then begin

   // Nothing fits (which the scalefactors are fitted against): the lengths of the first row, the values clipped to
   // them
   Row:=FirstRow;
   Entry:=0;
   result:=0;
   for Partition:=0 to 3 do begin
    aGranule.Lengths[Partition]:=MP3PartitionLimits[Row,Partition];
    for Index:=1 to MP3PartitionCounts[Row,Kind,Partition] do begin
     aGranule.Scalefactors[Entry]:=Min(aGranule.Scalefactors[Entry],(1 shl aGranule.Lengths[Partition])-1);
     inc(Entry);
    end;
    inc(result,MP3PartitionCounts[Row,Kind,Partition]*aGranule.Lengths[Partition]);
   end;
   aGranule.ScalefacRow:=Row;
  end;
  case aGranule.ScalefacRow of
   0:begin
    aGranule.ScalefacCompress:=((((aGranule.Lengths[0]*5)+aGranule.Lengths[1]) shl 4)+(aGranule.Lengths[2] shl 2))+aGranule.Lengths[3];
   end;
   1:begin
    aGranule.ScalefacCompress:=400+((((aGranule.Lengths[0]*5)+aGranule.Lengths[1]) shl 2)+aGranule.Lengths[2]);
   end;
   else begin
    aGranule.ScalefacCompress:=500+((aGranule.Lengths[0]*3)+aGranule.Lengths[1]);
   end;
  end;

 end;
end;

// The table that codes the pairs of aFrom to aTo-1 in the fewest bits, and those bits: among the tables that reach
// the largest value there
function TPasLLMAudioMP3Encoder.BestTable(const aGranule:TPasLLMAudioMP3EncoderGranule;const aFrom,aTo:TPasLLMInt32;out aBits:TPasLLMInt32):TPasLLMInt32;
var Line,Largest,Count,Candidate,ValueX,ValueY,Escapes,Index,Bits:TPasLLMInt32;
    Tables:array[0..5] of TPasLLMInt32;
    Sums:array[0..5] of TPasLLMInt32;
begin
 aBits:=0;
 result:=0;
 if aFrom>=aTo then begin
  exit;
 end;
 Largest:=0;
 for Line:=aFrom to aTo-1 do begin
  Largest:=Max(Largest,aGranule.Quantized[Line]);
 end;
 if Largest=0 then begin
  exit;
 end;

 // The candidates
 FillChar(Tables,SizeOf(Tables),#0);
 FillChar(Sums,SizeOf(Sums),#0);
 if Largest<=15 then begin
  Count:=MP3CandidateCounts[Largest];
  for Candidate:=0 to Count-1 do begin
   Tables[Candidate]:=MP3Candidates[Largest,Candidate];
  end;
 end else begin
  Count:=2;
  Tables[0]:=16;
  while TableLargest[Tables[0]]<Largest do begin
   inc(Tables[0]);
  end;
  Tables[1]:=24;
  while TableLargest[Tables[1]]<Largest do begin
   inc(Tables[1]);
  end;
 end;

 // Their bits in one pass, the values of 15 and more as 15 and linbits
 for Candidate:=0 to Count-1 do begin
  Sums[Candidate]:=0;
 end;
 Escapes:=0;
 Line:=aFrom;
 while Line<aTo do begin
  ValueX:=aGranule.Quantized[Line];
  ValueY:=aGranule.Quantized[Line+1];
  if ValueX>=15 then begin
   ValueX:=15;
   inc(Escapes);
  end;
  if ValueY>=15 then begin
   ValueY:=15;
   inc(Escapes);
  end;
  Index:=(ValueX shl 4) or ValueY;
  for Candidate:=0 to Count-1 do begin
   inc(Sums[Candidate],HuffmanCosts[Tables[Candidate],Index]);
  end;
  inc(Line,2);
 end;
 aBits:=high(TPasLLMInt32);
 for Candidate:=0 to Count-1 do begin
  Bits:=Sums[Candidate]+(Escapes*TableLinbits[Tables[Candidate]]);
  if Bits<aBits then begin
   aBits:=Bits;
   result:=Tables[Candidate];
  end;
 end;
end;

// The split of the big values of a normal block into its three regions that takes the fewest bits, each region with
// its best table: the bits of every table over every band first, then every split tried; the bits of the big values
// so coded
function TPasLLMAudioMP3Encoder.OptimizeRegions(var aGranule:TPasLLMAudioMP3EncoderGranule):TPasLLMInt32;
type TBandSums=array[0..22] of TPasLLMInt32;
     TTableSums=array[0..14] of TBandSums;
var BandCount,Band,Line,Last,ValueX,ValueY,Index,Table,Region0,Region1,First1,First2,Bits,Best,Largest:TPasLLMInt32;
    Bits0,Bits1,Bits2,Table0,Table1,Table2:TPasLLMInt32;
    Sums:TTableSums;
    Escapes:TBandSums;
    BandLargest:array[0..21] of TPasLLMInt32;

 // The bits of the bands aFrom to aTo-1 with the best table for them, which aTable takes
 function RegionBits(const aFrom,aTo:TPasLLMInt32;out aTable:TPasLLMInt32):TPasLLMInt32;
 var RegionLargest,Candidate,Family,Count,Linbits:TPasLLMInt32;
 begin
  aTable:=0;
  result:=0;
  if aFrom>=aTo then begin
   exit;
  end;
  RegionLargest:=0;
  for Candidate:=aFrom to aTo-1 do begin
   RegionLargest:=Max(RegionLargest,BandLargest[Candidate]);
  end;
  if RegionLargest=0 then begin
   exit;
  end;
  result:=high(TPasLLMInt32);
  if RegionLargest<=15 then begin
   for Candidate:=0 to 12 do begin
    if TableLargest[MP3PlainTables[Candidate]]>=RegionLargest then begin
     Count:=Sums[Candidate][aTo]-Sums[Candidate][aFrom];
     if Count<result then begin
      result:=Count;
      aTable:=MP3PlainTables[Candidate];
     end;
    end;
   end;
  end;
  for Family:=0 to 1 do begin
   Candidate:=16+(Family*8);
   while TableLargest[Candidate]<RegionLargest do begin
    inc(Candidate);
   end;
   Linbits:=TableLinbits[Candidate];
   Count:=(Sums[13+Family][aTo]-Sums[13+Family][aFrom])+(Linbits*(Escapes[aTo]-Escapes[aFrom]));
   if Count<result then begin
    result:=Count;
    aTable:=Candidate;
   end;
  end;
 end;

begin
 result:=0;
 Last:=aGranule.BigValues*2;
 aGranule.Region0Count:=0;
 aGranule.Region1Count:=0;
 aGranule.TableSelect[0]:=0;
 aGranule.TableSelect[1]:=0;
 aGranule.TableSelect[2]:=0;
 if Last=0 then begin
  exit;
 end;

 // The bands up to the end of the big values, and the sums of the bits of each table over the bands up to each: rows
 // 0 to 12 the plain tables, 13 the family of 16, 14 that of 24, both without their linbits, which the count of the
 // values of 15 and more gives
 BandCount:=0;
 while fLongEdges[BandCount]<Last do begin
  inc(BandCount);
 end;
 for Table:=0 to 14 do begin
  Sums[Table][0]:=0;
 end;
 Escapes[0]:=0;
 for Band:=0 to BandCount-1 do begin
  for Table:=0 to 14 do begin
   Sums[Table][Band+1]:=Sums[Table][Band];
  end;
  Escapes[Band+1]:=Escapes[Band];
  Largest:=0;
  Line:=fLongEdges[Band];
  while Line<Min(fLongEdges[Band+1],Last) do begin
   ValueX:=aGranule.Quantized[Line];
   ValueY:=aGranule.Quantized[Line+1];
   Largest:=Max(Largest,Max(ValueX,ValueY));
   if ValueX>=15 then begin
    ValueX:=15;
    inc(Escapes[Band+1]);
   end;
   if ValueY>=15 then begin
    ValueY:=15;
    inc(Escapes[Band+1]);
   end;
   Index:=(ValueX shl 4) or ValueY;
   for Table:=0 to 12 do begin
    inc(Sums[Table][Band+1],HuffmanCosts[MP3PlainTables[Table],Index]);
   end;
   inc(Sums[13][Band+1],HuffmanCosts[16,Index]);
   inc(Sums[14][Band+1],HuffmanCosts[24,Index]);
   inc(Line,2);
  end;
  BandLargest[Band]:=Largest;
 end;

 // Every split; regions beyond the big values are empty
 Best:=high(TPasLLMInt32);
 for Region0:=0 to Min(15,BandCount-1) do begin
  for Region1:=0 to 7 do begin
   First1:=Region0+1;
   First2:=Min((Region0+Region1)+2,BandCount);
   Bits0:=RegionBits(0,First1,Table0);
   Bits1:=RegionBits(First1,First2,Table1);
   Bits2:=RegionBits(First2,BandCount,Table2);
   Bits:=(Bits0+Bits1)+Bits2;
   if Bits<Best then begin
    Best:=Bits;
    aGranule.Region0Count:=Region0;
    aGranule.Region1Count:=Region1;
    aGranule.TableSelect[0]:=Table0;
    aGranule.TableSelect[1]:=Table1;
    aGranule.TableSelect[2]:=Table2;
   end;
   if ((Region0+Region1)+2)>=BandCount then begin
    break;
   end;
  end;
 end;
 result:=Best;
end;

// The Huffman bits of a granule: the zeros at the top in pairs, the quadruples of 0 and 1 below them with table A or
// B, the big values below those in their regions. With aSearch the split of a normal block into regions is searched,
// else it is guessed: region 0 up to about a third of the bands, region 1 up to about two thirds
function TPasLLMAudioMP3Encoder.HuffmanBits(var aGranule:TPasLLMAudioMP3EncoderGranule;const aSearch:boolean):TPasLLMInt32;
var Top,Count1Start,Line,Index,NonZero,BitsA,BitsB,Bits,BandCount,Region1Start,Region2Start,Last:TPasLLMInt32;
    Quantized:PPasLLMAudioMP3EncoderQuantized;
begin
 Quantized:=@aGranule.Quantized;

 // The zeros at the top, the quadruples
 Top:=MP3Lines;
 while (Top>=2) and (Quantized^[Top-1]=0) and (Quantized^[Top-2]=0) do begin
  dec(Top,2);
 end;
 Count1Start:=Top;
 while (Count1Start>=4) and (Quantized^[Count1Start-1]<=1) and (Quantized^[Count1Start-2]<=1) and
       (Quantized^[Count1Start-3]<=1) and (Quantized^[Count1Start-4]<=1) do begin
  dec(Count1Start,4);
 end;
 aGranule.BigValues:=Count1Start shr 1;
 aGranule.Count1End:=Top;
 BitsA:=0;
 BitsB:=0;
 Line:=Count1Start;
 while Line<Top do begin
  Index:=(((Quantized^[Line] shl 3) or (Quantized^[Line+1] shl 2)) or (Quantized^[Line+2] shl 1)) or Quantized^[Line+3];
  NonZero:=((Quantized^[Line]+Quantized^[Line+1])+Quantized^[Line+2])+Quantized^[Line+3];
  inc(BitsA,Count1Lengths[0,Index]+NonZero);
  inc(BitsB,4+NonZero);
  inc(Line,4);
 end;
 if BitsA<=BitsB then begin
  aGranule.Count1Table:=0;
  result:=BitsA;
 end else begin
  aGranule.Count1Table:=1;
  result:=BitsB;
 end;

 // The big values: of a normal block searched, with every table, or in the regions guessed; else in the two regions
 // of window switching
 Last:=Count1Start;
 if (aGranule.BlockType=0) and aSearch then begin
  inc(result,OptimizeRegions(aGranule));
  exit;
 end;
 if aGranule.BlockType=0 then begin
  if Last=0 then begin
   aGranule.Region0Count:=0;
   aGranule.Region1Count:=0;
  end else begin
   BandCount:=0;
   while fLongEdges[BandCount]<Last do begin
    inc(BandCount);
   end;
   aGranule.Region0Count:=Min(Max((((BandCount*35)+50) div 100)-1,0),15);
   aGranule.Region1Count:=Min(Max(((((BandCount*70)+50) div 100)-aGranule.Region0Count)-2,0),7);
  end;
  Region1Start:=fLongEdges[Min(aGranule.Region0Count+1,22)];
  Region2Start:=fLongEdges[Min((aGranule.Region0Count+aGranule.Region1Count)+2,22)];
 end else begin
  aGranule.Region0Count:=0;
  aGranule.Region1Count:=0;
  if aGranule.BlockType=2 then begin
   Region1Start:=fShortRegion1;
  end else begin
   Region1Start:=fSwitchRegion1;
  end;
  Region2Start:=MP3Lines;
 end;
 aGranule.TableSelect[0]:=BestTable(aGranule,0,Min(Region1Start,Last),Bits);
 inc(result,Bits);
 aGranule.TableSelect[1]:=BestTable(aGranule,Min(Region1Start,Last),Min(Region2Start,Last),Bits);
 inc(result,Bits);
 if aGranule.BlockType=0 then begin
  aGranule.TableSelect[2]:=BestTable(aGranule,Min(Region2Start,Last),Last,Bits);
  inc(result,Bits);
 end else begin
  aGranule.TableSelect[2]:=0;
 end;
end;

// A granule quantized for an offset in dB on the noise its entries may carry: the entries whose energy lies within
// that silent, the others at the coarsest step that keeps their noise within it, the scalefactors fitted; its bits
function TPasLLMAudioMP3Encoder.QuantizeGranule(var aGranule:TPasLLMAudioMP3EncoderGranule;const aOffset:TPasLLMDouble):TPasLLMInt32;
var Entry:TPasLLMInt32;
    Factor,Target:TPasLLMDouble;
    Any:boolean;
begin
 Factor:=Power(10.0,aOffset*MP3DecibelScale);
 Any:=false;
 for Entry:=0 to aGranule.Entries-1 do begin
  Target:=aGranule.Allowed[Entry]*Factor;
  if aGranule.Energy[Entry]<=Target then begin
   aGranule.Silent[Entry]:=true;
  end else begin
   aGranule.Silent[Entry]:=false;
   aGranule.Target[Entry]:=TargetExponent(aGranule,Entry,Target);
   Any:=true;
  end;
 end;
 if not Any then begin

  // Nothing to code
  FillChar(aGranule.Quantized,SizeOf(aGranule.Quantized),#0);
  FillChar(aGranule.Scalefactors,SizeOf(aGranule.Scalefactors),#0);
  aGranule.GlobalGain:=0;
  aGranule.ScalefacScale:=0;
  aGranule.Preflag:=false;
  aGranule.SubblockGain[0]:=0;
  aGranule.SubblockGain[1]:=0;
  aGranule.SubblockGain[2]:=0;
  aGranule.Part2Bits:=ScalefactorBits(aGranule,0);
  aGranule.Part3Bits:=HuffmanBits(aGranule,false);
  result:=aGranule.Part2Bits+aGranule.Part3Bits;
  exit;

 end;
 if aGranule.BlockType=2 then begin
  FitShort(aGranule);
 end else begin
  FitLong(aGranule);
 end;
 aGranule.Part2Bits:=ScalefactorBits(aGranule,0);
 aGranule.Part3Bits:=HuffmanBits(aGranule,false);
 result:=aGranule.Part2Bits+aGranule.Part3Bits;
end;

// The bits of the frame for an offset, every granule quantized for it; a granule whose bits would not fit
// part2_3_length takes the least offset at which they do, from then on in this frame
function TPasLLMAudioMP3Encoder.FrameBits(const aOffset:TPasLLMDouble):TPasLLMInt64;
var Granule,Channel,Iteration,Bits:TPasLLMInt32;
    LowOffset,HighOffset,MiddleOffset:TPasLLMDouble;
    Current:PPasLLMAudioMP3EncoderGranule;
begin
 result:=0;
 for Granule:=0 to fGranules-1 do begin
  for Channel:=0 to fChannels-1 do begin
   Current:=@fFrame[Granule][Channel];
   Bits:=QuantizeGranule(Current^,Max(aOffset,Current^.MinimumOffset));
   if Bits>MP3Part23Limit then begin
    LowOffset:=Max(aOffset,Current^.MinimumOffset);
    HighOffset:=MP3OffsetHighest;
    for Iteration:=1 to 14 do begin
     MiddleOffset:=(LowOffset+HighOffset)*0.5;
     if QuantizeGranule(Current^,MiddleOffset)<=MP3Part23Limit then begin
      HighOffset:=MiddleOffset;
     end else begin
      LowOffset:=MiddleOffset;
     end;
    end;
    Bits:=QuantizeGranule(Current^,HighOffset);
    while (Bits>MP3Part23Limit) and (HighOffset<MP3OffsetHighest) do begin
     HighOffset:=Min(HighOffset+0.25,MP3OffsetHighest);
     Bits:=QuantizeGranule(Current^,HighOffset);
    end;
    Current^.MinimumOffset:=HighOffset;
   end;
   inc(result,Bits);
  end;
 end;
end;

// The least offset at which the frame takes no more than aTarget bits, from an offset whose bits are known; the
// granules are left quantized for it. First the offset of the frame before is tried, then steps out from it,
// doubling, until the target lies between two offsets; then the bits, which fall about evenly with the offset, are
// interpolated between these, the excess of a bound halved each time the same bound stays twice, lest one side creep
function TPasLLMAudioMP3Encoder.FitOffset(const aTarget:TPasLLMInt64;const aStart:TPasLLMDouble;const aStartBits:TPasLLMInt64):TPasLLMDouble;
var LowOffset,HighOffset,MiddleOffset,LastOffset,Step,LowWeight,HighWeight:TPasLLMDouble;
    LowExcess,HighExcess,Bits,Tolerance:TPasLLMInt64;
    Iteration,Side:TPasLLMInt32;
begin

 // Where the known offset itself fills the target nearly enough, that
 Tolerance:=Max(16,aTarget div 200);
 if (aStartBits<=aTarget) and ((aTarget-aStartBits)<=Tolerance) then begin
  fOffset:=aStart;
  result:=aStart;
  exit;
 end;

 // The bounds known so far: below the lowest offset nothing is searched, the highest silences all
 LowOffset:=MP3OffsetLowest;
 LowExcess:=-1;
 HighOffset:=MP3OffsetHighest;
 HighExcess:=-aTarget;
 if aStartBits<=aTarget then begin
  HighOffset:=aStart;
  HighExcess:=aStartBits-aTarget;
 end else begin
  LowOffset:=aStart;
  LowExcess:=aStartBits-aTarget;
 end;
 LastOffset:=aStart;

 // The offset of the frame before, and steps out from it
 MiddleOffset:=Min(Max(fOffset,LowOffset+MP3OffsetMargin),HighOffset-MP3OffsetMargin);
 Step:=2.0;
 for Iteration:=1 to 8 do begin
  if (MiddleOffset<=LowOffset) or (MiddleOffset>=HighOffset) then begin
   break;
  end;
  Bits:=FrameBits(MiddleOffset);
  LastOffset:=MiddleOffset;
  if Bits<=aTarget then begin
   HighOffset:=MiddleOffset;
   HighExcess:=Bits-aTarget;
   if LowExcess>0 then begin
    break;
   end;
   MiddleOffset:=MiddleOffset-Step;
  end else begin
   LowOffset:=MiddleOffset;
   LowExcess:=Bits-aTarget;
   if HighOffset<MP3OffsetHighest then begin
    break;
   end;
   MiddleOffset:=MiddleOffset+Step;
  end;
  Step:=Step*2.0;
 end;

 // Nothing fits above the lowest offset unless the lowest itself does
 if LowExcess<=0 then begin
  if LastOffset<>LowOffset then begin
   Bits:=FrameBits(LowOffset);
   LastOffset:=LowOffset;
   if Bits<=aTarget then begin
    fOffset:=LowOffset;
    result:=LowOffset;
    exit;
   end;
   LowExcess:=Bits-aTarget;
  end else begin
   fOffset:=LowOffset;
   result:=LowOffset;
   exit;
  end;
 end;

 // Between the bounds
 LowWeight:=LowExcess;
 HighWeight:=HighExcess;
 Side:=0;
 for Iteration:=1 to 10 do begin
  if ((HighOffset-LowOffset)<MP3OffsetPrecision) or ((-HighExcess)<=Tolerance) then begin
   break;
  end;
  MiddleOffset:=LowOffset+((HighOffset-LowOffset)*(LowWeight/Max(1.0,LowWeight-HighWeight)));
  MiddleOffset:=Min(Max(MiddleOffset,LowOffset+((HighOffset-LowOffset)*MP3OffsetMargin)),HighOffset-((HighOffset-LowOffset)*MP3OffsetMargin));
  Bits:=FrameBits(MiddleOffset);
  LastOffset:=MiddleOffset;
  if Bits<=aTarget then begin
   HighOffset:=MiddleOffset;
   HighExcess:=Bits-aTarget;
   HighWeight:=HighExcess;
   if Side>0 then begin
    LowWeight:=LowWeight*0.5;
   end;
   Side:=1;
  end else begin
   LowOffset:=MiddleOffset;
   LowExcess:=Bits-aTarget;
   LowWeight:=LowExcess;
   if Side<0 then begin
    HighWeight:=HighWeight*0.5;
   end;
   Side:=-1;
  end;
 end;

 // The granules quantized for the bound that fits; as the search of each step starts from where the one before
 // ended, the bits there may come out a little otherwise than before, and the offset goes up until they fit
 if LastOffset<>HighOffset then begin
  Bits:=FrameBits(HighOffset);
  while (Bits>aTarget) and (HighOffset<MP3OffsetHighest) do begin
   HighOffset:=Min(HighOffset+0.25,MP3OffsetHighest);
   Bits:=FrameBits(HighOffset);
  end;
 end;
 fOffset:=HighOffset;
 result:=HighOffset;
end;

// MPEG-1: the groups of scalefactors which granule 1 takes over from granule 0 of each channel, where both are long
// blocks and every band of the group has the same scalefactor in both, or is silent in granule 1 (whose scalefactor
// does not matter then); granule 1 then codes the others alone
procedure TPasLLMAudioMP3Encoder.ShareScalefactors;
var Channel,Group,Band:TPasLLMInt32;
    First,Second:PPasLLMAudioMP3EncoderGranule;
    Same:boolean;
begin
 for Channel:=0 to fChannels-1 do begin
  fSCFSI[Channel]:=0;
  First:=@fFrame[0][Channel];
  Second:=@fFrame[1][Channel];
  if (First^.BlockType=2) or (Second^.BlockType=2) then begin
   continue;
  end;
  for Group:=0 to 3 do begin
   Same:=true;
   for Band:=MP3GroupFirst[Group] to MP3GroupFirst[Group+1]-1 do begin
    if (First^.Scalefactors[Band]<>Second^.Scalefactors[Band]) and (not Second^.Silent[Band]) then begin
     Same:=false;
     break;
    end;
   end;
   if Same then begin
    for Band:=MP3GroupFirst[Group] to MP3GroupFirst[Group+1]-1 do begin
     Second^.Scalefactors[Band]:=First^.Scalefactors[Band];
    end;
    fSCFSI[Channel]:=fSCFSI[Channel] or (8 shr Group);
   end;
  end;
  Second^.Part2Bits:=ScalefactorBits(Second^,fSCFSI[Channel]);
 end;
end;

// The scalefactors of a granule into the main data
procedure TPasLLMAudioMP3Encoder.WriteScalefactors(const aGranule:TPasLLMAudioMP3EncoderGranule;const aGranuleIndex,aChannel:TPasLLMInt32);
var Group,Band,Entry,Partition,Index,Kind:TPasLLMInt32;
begin
 if fMPEG1 then begin
  if aGranule.BlockType=2 then begin
   for Entry:=0 to 17 do begin
    fMainWriter.PutBits(aGranule.Scalefactors[Entry],aGranule.Lengths[0]);
   end;
   for Entry:=18 to 35 do begin
    fMainWriter.PutBits(aGranule.Scalefactors[Entry],aGranule.Lengths[1]);
   end;
  end else begin
   for Group:=0 to 3 do begin
    if (aGranuleIndex=0) or ((fSCFSI[aChannel] and (8 shr Group))=0) then begin
     for Band:=MP3GroupFirst[Group] to MP3GroupFirst[Group+1]-1 do begin
      if Group<2 then begin
       fMainWriter.PutBits(aGranule.Scalefactors[Band],aGranule.Lengths[0]);
      end else begin
       fMainWriter.PutBits(aGranule.Scalefactors[Band],aGranule.Lengths[1]);
      end;
     end;
    end;
   end;
  end;
 end else begin
  if aGranule.BlockType=2 then begin
   Kind:=1;
  end else begin
   Kind:=0;
  end;
  Entry:=0;
  for Partition:=0 to 3 do begin
   for Index:=1 to MP3PartitionCounts[aGranule.ScalefacRow,Kind,Partition] do begin
    fMainWriter.PutBits(aGranule.Scalefactors[Entry],aGranule.Lengths[Partition]);
    inc(Entry);
   end;
  end;
 end;
end;

// The Huffman codes of a granule into the main data: the pairs of the big values with the table of their region,
// each code followed by the linbits and the sign of x, then those of y; the quadruples with their signs
procedure TPasLLMAudioMP3Encoder.WriteHuffman(const aGranule:TPasLLMAudioMP3EncoderGranule);
var Line,Last,Region1Start,Region2Start,Table,Linbits,ValueX,ValueY,ClippedX,ClippedY,Index,Position:TPasLLMInt32;
begin
 Last:=aGranule.BigValues*2;
 if aGranule.BlockType=0 then begin
  Region1Start:=fLongEdges[Min(aGranule.Region0Count+1,22)];
  Region2Start:=fLongEdges[Min((aGranule.Region0Count+aGranule.Region1Count)+2,22)];
 end else begin
  if aGranule.BlockType=2 then begin
   Region1Start:=fShortRegion1;
  end else begin
   Region1Start:=fSwitchRegion1;
  end;
  Region2Start:=MP3Lines;
 end;
 Line:=0;
 while Line<Last do begin
  if Line<Region1Start then begin
   Table:=aGranule.TableSelect[0];
  end else if Line<Region2Start then begin
   Table:=aGranule.TableSelect[1];
  end else begin
   Table:=aGranule.TableSelect[2];
  end;
  if Table<>0 then begin
   Linbits:=TableLinbits[Table];
   ValueX:=aGranule.Quantized[Line];
   ValueY:=aGranule.Quantized[Line+1];
   if Linbits>0 then begin
    ClippedX:=Min(ValueX,15);
    ClippedY:=Min(ValueY,15);
   end else begin
    ClippedX:=ValueX;
    ClippedY:=ValueY;
   end;
   Index:=(ClippedX shl 4) or ClippedY;
   fMainWriter.PutBits(HuffmanCodes[Table,Index],HuffmanLengths[Table,Index]);
   if (Linbits>0) and (ClippedX=15) then begin
    fMainWriter.PutBits(ValueX-15,Linbits);
   end;
   if ValueX<>0 then begin
    fMainWriter.PutBits(ord(aGranule.Spectrum[Line]<0.0),1);
   end;
   if (Linbits>0) and (ClippedY=15) then begin
    fMainWriter.PutBits(ValueY-15,Linbits);
   end;
   if ValueY<>0 then begin
    fMainWriter.PutBits(ord(aGranule.Spectrum[Line+1]<0.0),1);
   end;
  end;
  inc(Line,2);
 end;

 // The quadruples
 Line:=Last;
 while Line<aGranule.Count1End do begin
  Index:=(((aGranule.Quantized[Line] shl 3) or (aGranule.Quantized[Line+1] shl 2)) or
          (aGranule.Quantized[Line+2] shl 1)) or aGranule.Quantized[Line+3];
  fMainWriter.PutBits(Count1Codes[aGranule.Count1Table,Index],Count1Lengths[aGranule.Count1Table,Index]);
  for Position:=0 to 3 do begin
   if aGranule.Quantized[Line+Position]<>0 then begin
    fMainWriter.PutBits(ord(aGranule.Spectrum[Line+Position]<0.0),1);
   end;
  end;
  inc(Line,4);
 end;
end;

// The header and the side information of the frame now coded (11172-3 2.4.1.3 and 2.4.1.7; 13818-3 for the lower
// rates), with main_data_begin the reservoir before it
procedure TPasLLMAudioMP3Encoder.BuildHead(const aBitRateIndex:TPasLLMInt32;const aPadding:boolean;var aFrame:TPasLLMAudioMP3EncoderPendingFrame);
var Granule,Channel,Window:TPasLLMInt32;
    Current:PPasLLMAudioMP3EncoderGranule;
begin
 fSideWriter.Clear;

 // The header: sync, version, Layer III, no CRC, bit rate, rate, padding, private, mode (joint stereo with mid/side
 // where it is on, or mono), copyright, original, emphasis
 fSideWriter.PutBits($7ff,11);
 if fMPEG1 then begin
  fSideWriter.PutBits(3,2);
 end else if fRateNumber>=3 then begin
  fSideWriter.PutBits(2,2);
 end else begin
  fSideWriter.PutBits(0,2);
 end;
 fSideWriter.PutBits(1,2);
 fSideWriter.PutBits(1,1);
 fSideWriter.PutBits(aBitRateIndex,4);
 fSideWriter.PutBits(fRateNumber mod 3,2);
 fSideWriter.PutBits(ord(aPadding),1);
 fSideWriter.PutBits(0,1);
 if fChannels=1 then begin
  fSideWriter.PutBits(3,2);
  fSideWriter.PutBits(0,2);
 end else begin
  fSideWriter.PutBits(1,2);
  if fMidSide then begin
   fSideWriter.PutBits(2,2);
  end else begin
   fSideWriter.PutBits(0,2);
  end;
 end;
 fSideWriter.PutBits(0,1);
 fSideWriter.PutBits(1,1);
 fSideWriter.PutBits(0,2);

 // main_data_begin, the private bits, the scfsi
 if fMPEG1 then begin
  fSideWriter.PutBits(fReservoir,9);
  if fChannels=1 then begin
   fSideWriter.PutBits(0,5);
  end else begin
   fSideWriter.PutBits(0,3);
  end;
  for Channel:=0 to fChannels-1 do begin
   fSideWriter.PutBits(fSCFSI[Channel],4);
  end;
 end else begin
  fSideWriter.PutBits(fReservoir,8);
  if fChannels=1 then begin
   fSideWriter.PutBits(0,1);
  end else begin
   fSideWriter.PutBits(0,2);
  end;
 end;

 // Each granule and channel
 for Granule:=0 to fGranules-1 do begin
  for Channel:=0 to fChannels-1 do begin
   Current:=@fFrame[Granule][Channel];
   fSideWriter.PutBits(Current^.Part2Bits+Current^.Part3Bits,12);
   fSideWriter.PutBits(Current^.BigValues,9);
   fSideWriter.PutBits(Current^.GlobalGain,8);
   if fMPEG1 then begin
    fSideWriter.PutBits(Current^.ScalefacCompress,4);
   end else begin
    fSideWriter.PutBits(Current^.ScalefacCompress,9);
   end;
   if Current^.BlockType<>0 then begin
    fSideWriter.PutBits(1,1);
    fSideWriter.PutBits(Current^.BlockType,2);
    fSideWriter.PutBits(0,1);
    fSideWriter.PutBits(Current^.TableSelect[0],5);
    fSideWriter.PutBits(Current^.TableSelect[1],5);
    for Window:=0 to 2 do begin
     if Current^.BlockType=2 then begin
      fSideWriter.PutBits(Current^.SubblockGain[Window],3);
     end else begin
      fSideWriter.PutBits(0,3);
     end;
    end;
   end else begin
    fSideWriter.PutBits(0,1);
    fSideWriter.PutBits(Current^.TableSelect[0],5);
    fSideWriter.PutBits(Current^.TableSelect[1],5);
    fSideWriter.PutBits(Current^.TableSelect[2],5);
    fSideWriter.PutBits(Current^.Region0Count,4);
    fSideWriter.PutBits(Current^.Region1Count,3);
   end;
   if fMPEG1 then begin
    fSideWriter.PutBits(ord(Current^.Preflag),1);
   end;
   fSideWriter.PutBits(Current^.ScalefacScale,1);
   fSideWriter.PutBits(Current^.Count1Table,1);
  end;
 end;

 // Into the frame
 aFrame.HeadBytes:=fSideWriter.Count;
 Move(fSideWriter.Bytes[0],aFrame.Head[0],aFrame.HeadBytes);
end;

// Bytes onto the end of the stream of main data
procedure TPasLLMAudioMP3Encoder.AppendMainData(const aData:PPasLLMUInt8;const aCount:TPasLLMInt32);
var Used:TPasLLMInt64;
begin
 if aCount<=0 then begin
  exit;
 end;
 Used:=fMainDataEnd-fMainDataBase;
 if (Used+aCount)>length(fMainData) then begin
  SetLength(fMainData,((Used+aCount)*2)+4096);
 end;
 if assigned(aData) then begin
  Move(aData^,fMainData[Used],aCount);
 end else begin
  FillChar(fMainData[Used],aCount,#0);
 end;
 inc(fMainDataEnd,aCount);
end;

// A frame into the stream: its header and side information, its payload out of the stream of main data; its place
// and the check sum kept for the Info tag
procedure TPasLLMAudioMP3Encoder.WriteFrame(const aFrame:TPasLLMAudioMP3EncoderPendingFrame);
var Total:TPasLLMInt32;
begin
 Total:=aFrame.HeadBytes+aFrame.PayloadBytes;
 if length(fFrameBuffer)<Total then begin
  SetLength(fFrameBuffer,Total*2);
 end;
 Move(aFrame.Head[0],fFrameBuffer[0],aFrame.HeadBytes);
 if aFrame.PayloadBytes>0 then begin
  Move(fMainData[aFrame.PayloadStart-fMainDataBase],fFrameBuffer[aFrame.HeadBytes],aFrame.PayloadBytes);
 end;
 fStream.WriteBuffer(fFrameBuffer[0],Total);
 fMusicCRC:=UpdateCRC(fMusicCRC,@fFrameBuffer[0],Total);
 if fFrameCount>=length(fFrameOffsets) then begin
  SetLength(fFrameOffsets,(fFrameCount*2)+1024);
 end;
 fFrameOffsets[fFrameCount]:=fAudioBytes;
 inc(fFrameCount);
 inc(fAudioBytes,Total);
end;

// The waiting frames whose payload the main data has filled, in their order; with aAll every one, the rest of its
// payload nought. Then the stream of main data lets go of what no frame needs any more
procedure TPasLLMAudioMP3Encoder.FlushFrames(const aAll:boolean);
var Index:TPasLLMInt32;
    Keep,Drop:TPasLLMInt64;
begin
 while fPendingCount>0 do begin
  if (fPending[0].PayloadStart+fPending[0].PayloadBytes)>fMainDataEnd then begin
   if aAll then begin
    AppendMainData(nil,(fPending[0].PayloadStart+fPending[0].PayloadBytes)-fMainDataEnd);
   end else begin
    break;
   end;
  end;
  WriteFrame(fPending[0]);
  for Index:=1 to fPendingCount-1 do begin
   fPending[Index-1]:=fPending[Index];
  end;
  dec(fPendingCount);
 end;
 if fPendingCount>0 then begin
  Keep:=fPending[0].PayloadStart;
 end else begin
  Keep:=Min(fPayloadEnd,fMainDataEnd);
 end;
 Drop:=Keep-fMainDataBase;
 if Drop>=65536 then begin
  Move(fMainData[Drop],fMainData[0],fMainDataEnd-Keep);
  fMainDataBase:=Keep;
 end;
end;

// The frame of the granules gathered: their stereo coding, the bits it may take and the offset that fills them, the
// final Huffman regions and scfsi; its main data onto the stream of main data, the frame waiting for its payload
procedure TPasLLMAudioMP3Encoder.EncodeFrame;
var Granule,Channel,Index,BitRateIndex,FrameBytes,PayloadBytes,UsedBytes:TPasLLMInt32;
    Padding:boolean;
    Demand,Target,Minimum,Maximum,Payload,Bits:TPasLLMInt64;
    Hardness:TPasLLMDouble;
    Current:PPasLLMAudioMP3EncoderGranule;
    Frame:TPasLLMAudioMP3EncoderPendingFrame;
begin

 // Stereo, and what the searches start from
 if fChannels=2 then begin
  ChooseStereo;
 end else begin
  fMidSide:=false;
 end;
 for Granule:=0 to fGranules-1 do begin
  for Channel:=0 to fChannels-1 do begin
   PrepareQuantization(fFrame[Granule][Channel]);
  end;
 end;
 fSCFSI[0]:=0;
 fSCFSI[1]:=0;

 if fMode=TPasLLMAudioMP3EncoderMode.CBR then begin

  // CBR: the payload of the frame, padded where the average needs it; the demand at the masking threshold itself,
  // which an easy frame takes and saves the rest into the reservoir, while a hard one spends from it, all of it
  // where it is much harder than the frames before, else down to two fifths
  BitRateIndex:=fBitRateIndex;
  if fMPEG1 then begin
   inc(fPaddingRemainder,(TPasLLMInt64(144000)*fBitRate) mod fSampleRate);
  end else begin
   inc(fPaddingRemainder,(TPasLLMInt64(72000)*fBitRate) mod fSampleRate);
  end;
  Padding:=fPaddingRemainder>=fSampleRate;
  if Padding then begin
   dec(fPaddingRemainder,fSampleRate);
  end;
  FrameBytes:=FrameBytesOf(BitRateIndex,Padding);
  PayloadBytes:=(FrameBytes-4)-fSideInfoBytes;
  Payload:=TPasLLMInt64(PayloadBytes)*8;
  Maximum:=Min(TPasLLMInt64(fReservoir+PayloadBytes)*8,TPasLLMInt64(fGranules*fChannels)*MP3Part23Limit);
  Minimum:=Max(0,TPasLLMInt64((fReservoir+PayloadBytes)-fReservoirMaximum)*8);
  Demand:=FrameBits(0.0);
  Hardness:=Demand/Max(1,Payload);
  if Demand<=Payload then begin
   Target:=Demand;
  end else if Hardness>(1.25*fHardness) then begin
   Target:=Min(Demand,Payload+(((TPasLLMInt64(fReservoir)*8)*9) div 10));
  end else begin
   Target:=Min(Demand,Payload+Max(0,TPasLLMInt64(fReservoir-((fReservoirMaximum*2) div 5))*8));
  end;
  fHardness:=(MP3HardnessKeep*fHardness)+(MP3HardnessTake*Hardness);
  Target:=Min(Max(Target,Minimum),Maximum);
  FitOffset(Target,0.0,Demand);

 end else begin

  // VBR: the offset of the quality, and the lowest bit rate that carries the frame with the reservoir; where even the
  // highest does not, the offset that fits it
  Padding:=false;
  PayloadBytes:=0;
  Demand:=FrameBits(fQualityOffset);
  BitRateIndex:=0;
  for Index:=14 downto 1 do begin
   if (TPasLLMInt64(((fReservoir+FrameBytesOf(Index,false))-4)-fSideInfoBytes)*8)>=Demand then begin
    BitRateIndex:=Index;
   end;
  end;
  if BitRateIndex=0 then begin
   BitRateIndex:=14;
   Target:=Min(TPasLLMInt64(((fReservoir+FrameBytesOf(BitRateIndex,false))-4)-fSideInfoBytes)*8,TPasLLMInt64(fGranules*fChannels)*MP3Part23Limit);
   FitOffset(Target,fQualityOffset,Demand);
  end;

 end;

 // The regions of the Huffman coding searched, scfsi
 for Granule:=0 to fGranules-1 do begin
  for Channel:=0 to fChannels-1 do begin
   Current:=@fFrame[Granule][Channel];
   Current^.Part3Bits:=HuffmanBits(Current^,true);
  end;
 end;
 if fMPEG1 then begin
  ShareScalefactors;
 end;

 // VBR: the bit rate once more from the bits as they are now, which the search of the regions and scfsi may have
 // lowered
 if fMode=TPasLLMAudioMP3EncoderMode.VBR then begin
  Bits:=0;
  for Granule:=0 to fGranules-1 do begin
   for Channel:=0 to fChannels-1 do begin
    inc(Bits,fFrame[Granule][Channel].Part2Bits+fFrame[Granule][Channel].Part3Bits);
   end;
  end;
  for Index:=BitRateIndex downto 1 do begin
   if (TPasLLMInt64(((fReservoir+FrameBytesOf(Index,false))-4)-fSideInfoBytes)*8)>=Bits then begin
    BitRateIndex:=Index;
   end;
  end;
  FrameBytes:=FrameBytesOf(BitRateIndex,false);
  PayloadBytes:=(FrameBytes-4)-fSideInfoBytes;
  if (fLowestBitRate=0) or (BitRateOfIndex(BitRateIndex)<fLowestBitRate) then begin
   fLowestBitRate:=BitRateOfIndex(BitRateIndex);
  end;
 end;

 // The main data
 fMainWriter.Clear;
 for Granule:=0 to fGranules-1 do begin
  for Channel:=0 to fChannels-1 do begin
   Current:=@fFrame[Granule][Channel];
   Bits:=fMainWriter.BitCount;
   WriteScalefactors(Current^,Granule,Channel);
   WriteHuffman(Current^);
   if (fMainWriter.BitCount-Bits)<>(Current^.Part2Bits+Current^.Part3Bits) then begin
    raise EPasLLMAudio.Create('MP3: bits of a granule miscounted');
   end;
  end;
 end;
 fMainWriter.Align;
 UsedBytes:=fMainWriter.Count;

 // The frame waits for its payload; the main data goes onto its stream; the reservoir takes what is left, and what
 // it cannot hold is stuffed
 BuildHead(BitRateIndex,Padding,Frame);
 Frame.PayloadBytes:=PayloadBytes;
 Frame.PayloadStart:=fPayloadEnd;
 if fPendingCount>=length(fPending) then begin
  FlushFrames(true);
 end;
 fPending[fPendingCount]:=Frame;
 inc(fPendingCount);
 if UsedBytes>0 then begin
  AppendMainData(@fMainWriter.Bytes[0],UsedBytes);
 end;
 inc(fPayloadEnd,PayloadBytes);
 fReservoir:=(fReservoir+PayloadBytes)-UsedBytes;
 if fReservoir<0 then begin
  raise EPasLLMAudio.Create('MP3: main data beyond the reservoir');
 end;
 if fReservoir>fReservoirMaximum then begin
  AppendMainData(nil,fReservoir-fReservoirMaximum);
  fReservoir:=fReservoirMaximum;
 end;
 FlushFrames(false);
end;

procedure TPasLLMAudioMP3Encoder.Write(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
var Count:TPasLLMInt32;
begin
 if fFinished or (aFrames<=0) then begin
  exit;
 end;
 if assigned(fResampler) then begin
  Count:=fResampler.Process(aSamples,aFrames,fResampled);
  if Count>0 then begin
   Feed(@fResampled[0],Count,false);
  end;
 end else begin
  Feed(aSamples,aFrames,false);
 end;
end;

procedure TPasLLMAudioMP3Encoder.Finish;
var Count:TPasLLMInt32;
    Granules,EndPosition:TPasLLMInt64;
    Tag:TPasLLMAudioMP3EncoderBytes;
begin
 if fFinished then begin
  exit;
 end;

 // What the resampler still holds, then silence until the last sample has come out of the decoder's delay, in whole
 // frames and two of them at the least (decoders look for two frames in a row before they take a stream for one):
 // the granules up to there encoded, which takes one more for the look ahead
 if assigned(fResampler) then begin
  Count:=fResampler.Flush(fResampled);
  if Count>0 then begin
   Feed(@fResampled[0],Count,false);
  end;
 end;
 Granules:=((MP3TotalDelay+fInputFrames)+(MP3Lines-1)) div MP3Lines;
 Granules:=Max((((Granules+fGranules)-1) div fGranules)*fGranules,2*fGranules);
 while fArrived<=Granules do begin
  Feed(nil,MP3Lines-fInputFill,true);
 end;
 FlushFrames(true);
 fFinished:=true;

 // The Info frame and the tag again, now that the counts are known
 EndPosition:=fStream.Position;
 WriteInfoFrame;
 if fTagBytes>0 then begin
  Tag:=BuildTag(true);
  if length(Tag)=fTagBytes then begin
   fStream.Position:=fStreamStart;
   fStream.WriteBuffer(Tag[0],fTagBytes);
  end;
 end;
 fStream.Position:=EndPosition;
end;

function PasLLMEncodeMP3(const aAudio:TPasLLMAudioSamples;const aBitRate:TPasLLMInt32;const aTags:TPasLLMAudioTags;out aData:TPasLLMUInt8DynamicArray):boolean;
const ChunkFrames=4096;
      // 40 dB above full scale: far beyond any sound, and within what the search of a frame for its bits reaches at
      // the lowest bit rates (impulses of 60 dB above full scale and more may leave a frame of 8 kbit/s no offset
      // that fits it)
      SampleLimit=100.0;
var Stream:TMemoryStream;
    Encoder:TPasLLMAudioMP3Encoder;
    Interleaved:TPasLLMAudioMP3EncoderValues;
    Mode:TPasLLMAudioMP3EncoderMode;
    Position,Count,Frame:TPasLLMSizeInt;
    Channel,BitRate,Quality:TPasLLMInt32;
    Source:PPasLLMFloat;
    Target:PPasLLMDouble;
    Value:TPasLLMDouble;
begin
 result:=false;
 aData:=nil;
 try
  aAudio.Validate;
  if aAudio.Channels>2 then begin
   exit;
  end;

  // CBR at a bit rate, or VBR at a quality
  if aBitRate>0 then begin
   Mode:=TPasLLMAudioMP3EncoderMode.CBR;
   BitRate:=aBitRate;
   Quality:=TPasLLMAudioMP3Encoder.DefaultQuality;
  end else begin
   Mode:=TPasLLMAudioMP3EncoderMode.VBR;
   BitRate:=TPasLLMAudioMP3Encoder.DefaultBitRate;
   if aBitRate<(-TPasLLMAudioMP3Encoder.MaximumQuality) then begin
    Quality:=TPasLLMAudioMP3Encoder.MaximumQuality;
   end else begin
    Quality:=-aBitRate;
   end;
  end;

  Stream:=TMemoryStream.Create;
  try
   Encoder:=TPasLLMAudioMP3Encoder.Create(Stream,aAudio.SampleRate,aAudio.Channels,Mode,BitRate,Quality,aTags);
   try

    // The channel-major floats interleaved as Double, a piece at a time; a value that is not a number as silence, and
    // none beyond SampleLimit
    Interleaved:=nil;
    SetLength(Interleaved,ChunkFrames*aAudio.Channels);
    Position:=0;
    while Position<aAudio.Frames do begin
     Count:=aAudio.Frames-Position;
     if Count>ChunkFrames then begin
      Count:=ChunkFrames;
     end;
     for Channel:=0 to aAudio.Channels-1 do begin
      Source:=@aAudio.Samples[(Channel*aAudio.Frames)+Position];
      Target:=@Interleaved[Channel];
      for Frame:=0 to Count-1 do begin
       Value:=Source^;
       if IsNan(Value) then begin
        Value:=0.0;
       end else if Value>SampleLimit then begin
        Value:=SampleLimit;
       end else if Value<(-SampleLimit) then begin
        Value:=-SampleLimit;
       end;
       Target^:=Value;
       inc(Source);
       inc(Target,aAudio.Channels);
      end;
     end;
     Encoder.Write(@Interleaved[0],Count);
     inc(Position,Count);
    end;
    Encoder.Finish;

   finally
    FreeAndNil(Encoder);
   end;

   // The stream as bytes
   SetLength(aData,Stream.Size);
   if length(aData)>0 then begin
    Stream.Position:=0;
    Stream.ReadBuffer(aData[0],length(aData));
   end;
   result:=true;

  finally
   FreeAndNil(Stream);
  end;
 except
  result:=false;
  aData:=nil;
 end;
end;

initialization
 InitializeTables;
end.
