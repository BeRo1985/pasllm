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
unit PasLLM.Audio.Vorbis;
{$i PasLLM.inc}

// Ogg Vorbis (Vorbis I): a decoder after the specification and an encoder.
//
// The decoder takes the packets of an Ogg stream (PasLLM.Audio.Ogg) and follows the Vorbis I specification: the
// identification, comment and setup headers (section 4.2), the codebooks with their Huffman trees assigned from the
// lengths (unordered, sparse and ordered entries, lookup types 0, 1 and 2, section 3), floors of type 0 (LSP, section
// 6) and type 1 (straight pieces, section 7), residues of type 0, 1 and 2 (section 8), mappings with square polar
// coupling and submaps, both block sizes with the windows of the specification, the inverse MDCT (computed as a
// DCT-IV through a complex FFT of a quarter of the block) and the overlap-add (section 4.3). It computes in doubles
// and returns floats. The granule positions trim the stream as appendix A.2 describes: a first page of audio whose
// granule position lies below what its packets return cuts the difference from the start, at most what the packets
// of that page return, and the last page cuts the end, at most what the packets of that page return. A chained
// stream continues with each further link of the same channel count and rate; a link with another one, or with
// broken headers, ends the decoding there. An audio packet that cannot be decoded (not audio, a mode that does not
// exist, the end of the packet before the window flags) is passed over; a truncated stream returns what it holds
// intact. Malformed headers of the first link, or data without a Vorbis stream, give false. The channels come in
// the order of the stream (section 4.3.9).
//
// The encoder writes Ogg Vorbis from samples as doubles, one to eight channels in the order the specification gives
// them, at any rate, its quality on the usual scale of -1 (smallest) to 10 (best).
//
// The stream: the identification header alone on the first page, the comment header (the tags as NAME=value and the
// vendor) and the setup header together after it, the page flushed behind them; then one packet per block, the
// granule position of each page the sample where the decoding of its last packet ends, the last page the exact count
// of the samples given, which trims the end of the last block. The pages after the first and the fourth packet of
// audio are flushed: so the first page of audio is never the last one as well, and decoders that lose their count of
// the samples at the fourth packet find it again before the end (Finish lays out streams of up to three long blocks
// so that the fourth packet is not the last).
//
// Blocks: two sizes, a long one of about 46 ms (2048 samples at 44.1 and 48 kHz) and a short one of an eighth of it.
// The signal is cut into slots of half a long block; a slot holds one long block or eight short ones, which together
// take the place of the long one, so that the long blocks around them stay on the grid of the slots and their
// windows only change the slope towards the short ones, as the specification describes it. A slot becomes short
// where an attack lies within it: the energy of the first difference of the samples, in pieces of a quarter of a
// short block, jumping above a multiple of its mean over the pieces before. The first block is centred on the first
// sample, so that the decoder begins with it.
//
// Each block of each channel: the window of the specification (the sine of a squared sine), the MDCT of its samples
// (folded into a DCT-IV, computed through a complex FFT of a quarter of the size), and the masking model of
// TPasLLMAudioPsychoacoustics (one instance per channel and size of block: the one of the long blocks follows every
// slot, the one of the short blocks their grid within a run of them) giving the noise each line may carry unheard.
// That noise is moved by the quality's offset in decibels, by up to 5 dB up for tonal partitions and down for noisy
// ones (the model's distance of 29 dB below a tone and 6 dB below noise asks too much of the one and too little of
// the other), and by 10 dB down below 200 Hz, fading out up to 800 Hz.
//
// Floor 1: the noise allowed, as the step size of the quantization (the square root of twelve times it), is fitted
// by a line of straight pieces in steps of 1.1 dB through 15 posts for long blocks and 11 for short ones, spaced
// evenly on ln(1+f/300 Hz) up to the end of the band; each post takes the lower of the mean over its part of the
// spectrum and the lowest value there plus two steps. Few posts cost fewer bits than following the threshold closely
// saves in the residue. The posts are coded in the order of a bisection, each predicted from its two neighbors as the
// decoder does, and left as predicted within one step; each partition of posts takes the subclass books that cost
// the fewest bits, the master book coding the choice. The curve is then drawn exactly as the decoder will draw it.
//
// Residue: each line divided by the floor and rounded to an integer (with a dead zone slightly wider than half a
// step at low qualities), nothing above the band of the quality. Coupled pairs (stereo, and the front and rear pairs
// of the surround layouts) use square polar coupling: below the stereo point of the quality losslessly on the
// rounded values, above it as one magnitude for both with an angle of nought, the magnitude keeping the energy of
// both channels. A pair is coded with residue type 2 (its two vectors interleaved), a single channel (centre, rear
// centre, LFE) with residue type 1; the LFE channel only up to 200 Hz. Partitions of 16 lines are classified by what
// each class would cost in bits; the classes run from all nought over lattice books of -1 to 1, -2 to 2, -4 to 4 and
// -8 to 8 to cascades of passes in steps of 6561, 729, 81, 9 and 1. A channel whose rounded residue is nought
// everywhere is coded as unused.
//
// The codebooks (their lengths, the floor classes and the residue classes) come from PasLLM.Audio.Vorbis.Codebooks,
// trained on synthesized material, one set of lengths per range of the quality; the codewords follow from the
// lengths as the specification assigns them. The rate of the stream is free; its nominal bit rate in the
// identification header is the one of the scale (NominalBitRate), the upper and lower ones are left unset.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Ogg,
     PasLLM.Audio.Psychoacoustics;

type TPasLLMAudioVorbisDoubles=array of TPasLLMDouble;

     TPasLLMAudioVorbisDoubleArray=array[0..65535] of TPasLLMDouble;
     PPasLLMAudioVorbisDoubleArray=^TPasLLMAudioVorbisDoubleArray;

     TPasLLMAudioVorbisDoublesPerFlag=array[boolean] of TPasLLMAudioVorbisDoubles;

     TPasLLMAudioVorbisBooleans=array of boolean;

     TPasLLMAudioVorbisVectors=array of PPasLLMAudioVorbisDoubleArray;

     // A codebook of the setup header (section 3.2): the length of the codeword of each entry (zero for an unused
     // one), the Huffman tree built from them with a table for the first bits, and for lookup types 1 and 2 the
     // values of the vectors
     TPasLLMAudioVorbisDecoderCodebook=record
      Dimensions:TPasLLMInt32;
      Entries:TPasLLMInt32;
      UsedEntries:TPasLLMInt32;
      // The one used entry of a single-entry codebook, otherwise -1
      SingleEntry:TPasLLMInt32;
      LookupType:TPasLLMInt32;
      MinimumValue:TPasLLMDouble;
      DeltaValue:TPasLLMDouble;
      SequenceP:boolean;
      LookupValues:TPasLLMInt32;
      Multiplicands:TPasLLMInt32DynamicArray;
      Lengths:TPasLLMUInt8DynamicArray;
      // The table over the first FastBits bits of a codeword (the first bit lowest): a leaf as entry*32+length, or
      // -(node+1) for the node of the tree where a longer codeword goes on
      FastBits:TPasLLMInt32;
      FastTable:TPasLLMInt32DynamicArray;
      // The tree: the children of node i at 2*i (bit 0) and 2*i+1 (bit 1), a node index above zero or a leaf as
      // -(entry+1)
      Tree:TPasLLMInt32DynamicArray;
      // The vectors of all entries one after the other, where they were computed beforehand
      Precomputed:boolean;
      Vectors:TPasLLMAudioVorbisDoubles;
     end;
     PPasLLMAudioVorbisDecoderCodebook=^TPasLLMAudioVorbisDecoderCodebook;

     TPasLLMAudioVorbisDecoderCodebooks=array of TPasLLMAudioVorbisDecoderCodebook;

     // The lists of a floor of type 1, of 65 values at most (section 7.2.2)
     TPasLLMAudioVorbisFloorValues=array[0..64] of TPasLLMInt32;

     TPasLLMAudioVorbisFloorFlags=array[0..64] of boolean;

     TPasLLMAudioVorbisFloorPartitionClasses=array[0..31] of TPasLLMInt32;

     TPasLLMAudioVorbisFloorClassValues=array[0..15] of TPasLLMInt32;

     TPasLLMAudioVorbisFloorSubclassBooks=array[0..15,0..7] of TPasLLMInt32;

     TPasLLMAudioVorbisFloorMaps=array[boolean] of TPasLLMInt32DynamicArray;

     // A floor of type 0 (section 6.2.1) or type 1 (section 7.2.2), with the Bark map of type 0 for both block sizes
     // and the neighbors and the order of the posts of type 1
     TPasLLMAudioVorbisDecoderFloor=record
      FloorType:TPasLLMInt32;
      Order:TPasLLMInt32;
      Rate:TPasLLMInt32;
      BarkMapSize:TPasLLMInt32;
      AmplitudeBits:TPasLLMInt32;
      AmplitudeOffset:TPasLLMInt32;
      CountBooks:TPasLLMInt32;
      Books:TPasLLMAudioVorbisFloorClassValues;
      Maps:TPasLLMAudioVorbisFloorMaps;
      Partitions:TPasLLMInt32;
      PartitionClasses:TPasLLMAudioVorbisFloorPartitionClasses;
      ClassDimensions:TPasLLMAudioVorbisFloorClassValues;
      ClassSubclasses:TPasLLMAudioVorbisFloorClassValues;
      ClassMasterbooks:TPasLLMAudioVorbisFloorClassValues;
      SubclassBooks:TPasLLMAudioVorbisFloorSubclassBooks;
      Multiplier:TPasLLMInt32;
      CountValues:TPasLLMInt32;
      XList:TPasLLMAudioVorbisFloorValues;
      LowNeighbor:TPasLLMAudioVorbisFloorValues;
      HighNeighbor:TPasLLMAudioVorbisFloorValues;
      Sorted:TPasLLMAudioVorbisFloorValues;
     end;
     PPasLLMAudioVorbisDecoderFloor=^TPasLLMAudioVorbisDecoderFloor;

     TPasLLMAudioVorbisDecoderFloors=array of TPasLLMAudioVorbisDecoderFloor;

     TPasLLMAudioVorbisResidueBooks=array[0..63,0..7] of TPasLLMInt32;

     TPasLLMAudioVorbisResidueCascades=array[0..63] of TPasLLMInt32;

     // A residue of type 0, 1 or 2 (section 8.6.1): the book of each class in each pass, -1 for none, and the last
     // pass any class has a book for
     TPasLLMAudioVorbisDecoderResidue=record
      ResidueType:TPasLLMInt32;
      ResidueBegin:TPasLLMInt32;
      ResidueEnd:TPasLLMInt32;
      PartitionSize:TPasLLMInt32;
      Classifications:TPasLLMInt32;
      Classbook:TPasLLMInt32;
      Books:TPasLLMAudioVorbisResidueBooks;
      LastPass:TPasLLMInt32;
     end;
     PPasLLMAudioVorbisDecoderResidue=^TPasLLMAudioVorbisDecoderResidue;

     TPasLLMAudioVorbisDecoderResidues=array of TPasLLMAudioVorbisDecoderResidue;

     TPasLLMAudioVorbisCouplingChannels=array[0..255] of TPasLLMInt32;

     TPasLLMAudioVorbisSubmapValues=array[0..15] of TPasLLMInt32;

     // A mapping of type 0 (section 4.2.4): its coupling steps, the submap of each channel, the floor and the residue
     // of each submap
     TPasLLMAudioVorbisDecoderMapping=record
      Submaps:TPasLLMInt32;
      CouplingSteps:TPasLLMInt32;
      Magnitudes:TPasLLMAudioVorbisCouplingChannels;
      Angles:TPasLLMAudioVorbisCouplingChannels;
      Mux:TPasLLMInt32DynamicArray;
      SubmapFloors:TPasLLMAudioVorbisSubmapValues;
      SubmapResidues:TPasLLMAudioVorbisSubmapValues;
     end;
     PPasLLMAudioVorbisDecoderMapping=^TPasLLMAudioVorbisDecoderMapping;

     TPasLLMAudioVorbisDecoderMappings=array of TPasLLMAudioVorbisDecoderMapping;

     TPasLLMAudioVorbisDecoderMode=record
      BlockFlag:boolean;
      Mapping:TPasLLMInt32;
     end;
     PPasLLMAudioVorbisDecoderMode=^TPasLLMAudioVorbisDecoderMode;

     TPasLLMAudioVorbisDecoderModes=array of TPasLLMAudioVorbisDecoderMode;

     // What the decoder keeps for a channel: its residue and then spectrum, the right half of its last windowed
     // block, the samples of the last packet, and the floor decoded from the packet
     TPasLLMAudioVorbisDecoderChannel=record
      Spectrum:TPasLLMAudioVorbisDoubles;
      Overlap:TPasLLMAudioVorbisDoubles;
      Output:TPasLLMAudioVorbisDoubles;
      FloorUsed:boolean;
      DecodeResidue:boolean;
      FloorY:TPasLLMAudioVorbisFloorValues;
      Amplitude:TPasLLMDouble;
      Coefficients:TPasLLMAudioVorbisDoubles;
     end;
     PPasLLMAudioVorbisDecoderChannel=^TPasLLMAudioVorbisDecoderChannel;

     TPasLLMAudioVorbisDecoderChannels=array of TPasLLMAudioVorbisDecoderChannel;

     TPasLLMAudioVorbisBlockSizes=array[boolean] of TPasLLMInt32;

     TPasLLMAudioVorbisFFTs=array[boolean] of TPasLLMAudioFFT;

     { TPasLLMAudioVorbisDecoder }

     // A decoder of the packets of one Vorbis I stream: the three headers, then the audio packets one by one, each
     // giving the samples from the centre of the block before to the centre of its own (none for the first one)
     TPasLLMAudioVorbisDecoder=class
      public
       const MaximumFastBits=10;
             // How many codebook values are computed beforehand in all; the vectors of further books are computed
             // where they are used
             MaximumPrecomputedValues=1 shl 22;
      private
       fHeaders:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fSampleRate:TPasLLMInt32;
       fBitRateMaximum:TPasLLMInt32;
       fBitRateNominal:TPasLLMInt32;
       fBitRateMinimum:TPasLLMInt32;
       fBlockSizes:TPasLLMAudioVorbisBlockSizes;
       fVendor:TPasLLMUTF8String;
       fComments:TPasLLMAudioTagComments;
       fCodebooks:TPasLLMAudioVorbisDecoderCodebooks;
       fFloors:TPasLLMAudioVorbisDecoderFloors;
       fResidues:TPasLLMAudioVorbisDecoderResidues;
       fMappings:TPasLLMAudioVorbisDecoderMappings;
       fModes:TPasLLMAudioVorbisDecoderModes;
       fModeBits:TPasLLMInt32;
       fPrecomputedValues:TPasLLMInt64;
       fMaximumDimensions:TPasLLMInt32;
       fMaximumOrder:TPasLLMInt32;
       // The transforms of both block sizes: the FFT of a quarter of the block, the turns before and after it, the
       // rising slope of the window over half the block
       fFFTs:TPasLLMAudioVorbisFFTs;
       fPreCos:TPasLLMAudioVorbisDoublesPerFlag;
       fPreSin:TPasLLMAudioVorbisDoublesPerFlag;
       fPostCos:TPasLLMAudioVorbisDoublesPerFlag;
       fPostSin:TPasLLMAudioVorbisDoublesPerFlag;
       fSlopes:TPasLLMAudioVorbisDoublesPerFlag;
       fFFTInput:TPasLLMAudioFFT.TComplexValues;
       fFFTOutput:TPasLLMAudioFFT.TComplexValues;
       // The channels and the work of a packet
       fChannelStates:TPasLLMAudioVorbisDecoderChannels;
       fTargets:TPasLLMAudioVorbisVectors;
       fTargetDecode:TPasLLMAudioVorbisBooleans;
       fPartitionTargets:TPasLLMAudioVorbisVectors;
       fPartitionDecode:TPasLLMAudioVorbisBooleans;
       fInterleaved:TPasLLMAudioVorbisDoubles;
       fClassifications:TPasLLMInt32DynamicArray;
       fEntries:TPasLLMInt32DynamicArray;
       fVector:TPasLLMAudioVorbisDoubles;
       fCosines:TPasLLMAudioVorbisDoubles;
       fTransform:TPasLLMAudioVorbisDoubles;
       fBlock:TPasLLMAudioVorbisDoubles;
       fFloorCurve:TPasLLMInt32DynamicArray;
       // The block before: whether there is one and whether it was long
       fHavePrevious:boolean;
       fPreviousLong:boolean;
       // The packet being read, its size in bits, the position in it, and whether a read went past its end
       fPacket:PPasLLMUInt8Array;
       fPacketBits:TPasLLMInt64;
       fPosition:TPasLLMInt64;
       fEndOfPacket:boolean;
       procedure BeginPacket(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
       function ReadBits(const aCount:TPasLLMInt32):TPasLLMUInt32;
       function ReadWideBits(const aCount:TPasLLMInt32):TPasLLMUInt64;
       function PeekBits(const aCount:TPasLLMInt32):TPasLLMUInt32; {$ifdef CAN_INLINE}inline;{$endif}
       function ReadText(const aLength:TPasLLMSizeInt):TPasLLMUTF8String;
       function ReadHeaderStart(const aType:TPasLLMInt32):boolean;
       function DecodeEntry(const aBook:PPasLLMAudioVorbisDecoderCodebook):TPasLLMInt32;
       procedure ComputeVector(const aBook:PPasLLMAudioVorbisDecoderCodebook;const aEntry:TPasLLMInt32;const aTarget:PPasLLMAudioVorbisDoubleArray);
       function EntryVector(const aBook:PPasLLMAudioVorbisDecoderCodebook;const aEntry:TPasLLMInt32):PPasLLMAudioVorbisDoubleArray; {$ifdef CAN_INLINE}inline;{$endif}
       function BuildHuffman(const aBook:PPasLLMAudioVorbisDecoderCodebook):boolean;
       function ReadCodebook(const aBook:PPasLLMAudioVorbisDecoderCodebook):boolean;
       function ReadFloorZero(const aFloor:PPasLLMAudioVorbisDecoderFloor):boolean;
       function ReadFloorOne(const aFloor:PPasLLMAudioVorbisDecoderFloor):boolean;
       function ReadResidue(const aResidue:PPasLLMAudioVorbisDecoderResidue):boolean;
       function ReadMapping(const aMapping:PPasLLMAudioVorbisDecoderMapping):boolean;
       function DecodeIdentificationHeader:boolean;
       function DecodeCommentHeader:boolean;
       function DecodeSetupHeader:boolean;
       procedure ReleaseTransforms;
       procedure SetupTransforms;
       function DecodeFloorZero(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel):boolean;
       function DecodeFloorOne(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel):boolean;
       procedure SynthesizeFloorZero(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel;const aLong:boolean;const aCount:TPasLLMInt32);
       procedure SynthesizeFloorOne(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel;const aCount:TPasLLMInt32);
       function DecodePartition(const aBook:PPasLLMAudioVorbisDecoderCodebook;const aTarget:PPasLLMAudioVorbisDoubleArray;const aOffset,aSize:TPasLLMInt32;const aInterleave:boolean):boolean;
       procedure DecodePartitions(const aResidue:PPasLLMAudioVorbisDecoderResidue;const aVectors,aActualSize:TPasLLMInt32);
       procedure DecodeResidue(const aResidue:PPasLLMAudioVorbisDecoderResidue;const aCount,aSize:TPasLLMInt32);
       procedure InverseTransform(const aLong:boolean;const aSpectrum:PPasLLMAudioVorbisDoubleArray);
       procedure ApplyWindow(const aLong,aPreviousFlag,aNextFlag:boolean);
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       // Forgets the headers, for the next link of a chained stream
       procedure Reset;
       // Forgets the block before, so that the next audio packet only primes the overlap again
       procedure Restart;
       // The next of the three headers; false where it is malformed or another packet comes
       function DecodeHeader(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;
       // An audio packet: the count of frames it returns, each channel's in Output of ChannelStates, or -1 where
       // the packet is passed over
       function DecodeAudio(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):TPasLLMInt32;
      public
       property HeadersDone:TPasLLMInt32 read fHeaders;
       property Channels:TPasLLMInt32 read fChannels;
       property SampleRate:TPasLLMInt32 read fSampleRate;
       property BitRateMaximum:TPasLLMInt32 read fBitRateMaximum;
       property BitRateNominal:TPasLLMInt32 read fBitRateNominal;
       property BitRateMinimum:TPasLLMInt32 read fBitRateMinimum;
       property BlockSizes:TPasLLMAudioVorbisBlockSizes read fBlockSizes;
       property Vendor:TPasLLMUTF8String read fVendor;
       property Comments:TPasLLMAudioTagComments read fComments;
       property ChannelStates:TPasLLMAudioVorbisDecoderChannels read fChannelStates;
     end;

     TPasLLMAudioVorbisEncoderValues=array of TPasLLMDouble;

     TPasLLMAudioVorbisEncoderIntegers=array of TPasLLMInt32;

     TPasLLMAudioVorbisEncoderBytes=array of TPasLLMUInt8;

     TPasLLMAudioVorbisEncoderWords=array of TPasLLMUInt32;

     TPasLLMAudioVorbisEncoderCounts=array of TPasLLMInt64;

     TPasLLMAudioVorbisEncoderBooleans=array of boolean;

     TPasLLMAudioVorbisEncoderChannelValues=array of TPasLLMAudioVorbisEncoderValues;

     TPasLLMAudioVorbisEncoderChannelIntegers=array of TPasLLMAudioVorbisEncoderIntegers;

     TPasLLMAudioVorbisEncoderCountTable=array of TPasLLMAudioVorbisEncoderCounts;

     TPasLLMAudioVorbisEncoderValueArray=array[0..65535] of TPasLLMDouble;
     PPasLLMAudioVorbisEncoderValueArray=^TPasLLMAudioVorbisEncoderValueArray;

     TPasLLMAudioVorbisEncoderIntegerArray=array[0..65535] of TPasLLMInt32;
     PPasLLMAudioVorbisEncoderIntegerArray=^TPasLLMAudioVorbisEncoderIntegerArray;

     // The books of the passes of a residue class, -1 where a pass has none
     TPasLLMAudioVorbisEncoderPassBooks=array[0..7] of TPasLLMInt32;

     TPasLLMAudioVorbisEncoderClassBooks=array of TPasLLMAudioVorbisEncoderPassBooks;

     // The subclass books of a floor class, -1 for the one that codes nought only
     TPasLLMAudioVorbisEncoderSubbooks=array[0..7] of TPasLLMInt32;

     TPasLLMAudioVorbisEncoderFreeBlocks=array[0..32] of TPasLLMInt64;

     TPasLLMAudioVorbisEncoderModels=array of TPasLLMAudioPsychoacoustics;

     // A codebook: its shape (dimensions, entries, and for a lattice its values Minimum+Delta*m for m from nought to
     // Values-1 in each dimension), the length of the codeword of each entry, and the codewords with their bits
     // reversed, as the packing of Vorbis writes the lowest bit first
     TPasLLMAudioVorbisEncoderBook=record
      Dimensions:TPasLLMInt32;
      Entries:TPasLLMInt32;
      Lookup:TPasLLMInt32;
      Minimum:TPasLLMInt32;
      Delta:TPasLLMInt32;
      Values:TPasLLMInt32;
      Lengths:TPasLLMAudioVorbisEncoderBytes;
      Codewords:TPasLLMAudioVorbisEncoderWords;
     end;
     PPasLLMAudioVorbisEncoderBook=^TPasLLMAudioVorbisEncoderBook;

     TPasLLMAudioVorbisEncoderBooks=array of TPasLLMAudioVorbisEncoderBook;

     // A floor class: the posts it codes at once, the bits of the subclass of each, its master book and its subclass
     // books
     TPasLLMAudioVorbisEncoderFloorClass=record
      Dimensions:TPasLLMInt32;
      SubclassBits:TPasLLMInt32;
      Masterbook:TPasLLMInt32;
      Subbooks:TPasLLMAudioVorbisEncoderSubbooks;
     end;
     PPasLLMAudioVorbisEncoderFloorClass=^TPasLLMAudioVorbisEncoderFloorClass;

     TPasLLMAudioVorbisEncoderFloorClasses=array of TPasLLMAudioVorbisEncoderFloorClass;

     TPasLLMAudioVorbisEncoderFloorPartitionLists=array[boolean] of TPasLLMAudioVorbisEncoderIntegers;

     // A residue layout: the size of a partition (of the interleaved vector), the book of the classifications, the
     // books of each class, and from them what each class can reach and costs
     TPasLLMAudioVorbisEncoderResidueLayout=record
      PartitionSize:TPasLLMInt32;
      Classbook:TPasLLMInt32;
      Books:TPasLLMAudioVorbisEncoderClassBooks;
      Reach:TPasLLMAudioVorbisEncoderIntegers;
      ClassCost:TPasLLMAudioVorbisEncoderValues;
      LastPass:TPasLLMInt32;
     end;
     PPasLLMAudioVorbisEncoderResidueLayout=^TPasLLMAudioVorbisEncoderResidueLayout;

     TPasLLMAudioVorbisEncoderResidueLayouts=array[0..1] of TPasLLMAudioVorbisEncoderResidueLayout;

     TPasLLMAudioVorbisEncoderResidueEnds=array[0..2] of TPasLLMInt32;

     { TPasLLMAudioVorbisEncoderSetup }

     // The codebooks and the classes of floors and residues an encoder works with: either the trained tables
     // (CreateTrained), or built through the methods below, as the training does
     TPasLLMAudioVorbisEncoderSetup=class
      public
       const ResidueLayoutPair=0;
             ResidueLayoutSingle=1;
             MaximumLength=24;
      private
       fBooks:TPasLLMAudioVorbisEncoderBooks;
       fCountBooks:TPasLLMInt32;
       fFloorClasses:TPasLLMAudioVorbisEncoderFloorClasses;
       fCountFloorClasses:TPasLLMInt32;
       fFloorPartitions:TPasLLMAudioVorbisEncoderFloorPartitionLists;
       fResidues:TPasLLMAudioVorbisEncoderResidueLayouts;
       fPrepared:boolean;
       function GetCountBooks:TPasLLMInt32;
       function GetBook(const aIndex:TPasLLMInt32):PPasLLMAudioVorbisEncoderBook;
       function AssignCodewords(var aBook:TPasLLMAudioVorbisEncoderBook):boolean;
      public
       constructor Create; reintroduce;
       // The setup of the tables for aQuality, with the lengths of the range of qualities it lies in
       constructor CreateTrained(const aQuality:TPasLLMDouble);
       destructor Destroy; override;
       function AddBook(const aDimensions,aEntries,aLookup,aMinimum,aDelta,aValues:TPasLLMInt32):TPasLLMInt32;
       procedure SetLengths(const aBook:TPasLLMInt32;const aLengths:array of TPasLLMUInt8);
       // Lengths from a model of the distribution: small values more likely than large ones
       procedure SetDefaultLengths(const aBook:TPasLLMInt32);
       function AddFloorClass(const aDimensions,aSubclassBits,aMasterbook:TPasLLMInt32;const aSubbooks:array of TPasLLMInt32):TPasLLMInt32;
       procedure SetFloorPartitions(const aLong:boolean;const aClasses:array of TPasLLMInt32);
       // aBooks: eight per class, -1 for a pass without a book
       procedure SetResidue(const aLayout,aPartitionSize,aClassbook:TPasLLMInt32;const aBooks:array of TPasLLMInt32);
       // The codewords from the lengths and the costs of the classes; raises where a book is not complete
       procedure Prepare;
       // The lengths of a Huffman code of aWeights, none longer than aMaximumLength
       class procedure HuffmanLengths(const aWeights:array of TPasLLMDouble;const aMaximumLength:TPasLLMInt32;var aLengths:TPasLLMAudioVorbisEncoderBytes); static;
      public
       property CountBooks:TPasLLMInt32 read GetCountBooks;
       property Books[const aIndex:TPasLLMInt32]:PPasLLMAudioVorbisEncoderBook read GetBook;
     end;

     { TPasLLMAudioVorbisEncoderStatistics }

     // How often each entry of each book was written, for the training of the lengths
     TPasLLMAudioVorbisEncoderStatistics=class
      private
       fCounts:TPasLLMAudioVorbisEncoderCountTable;
      public
       constructor Create(const aSetup:TPasLLMAudioVorbisEncoderSetup); reintroduce;
       destructor Destroy; override;
       procedure Clear;
       procedure Add(const aBook,aEntry:TPasLLMInt32);
       function Count(const aBook,aEntry:TPasLLMInt32):TPasLLMInt64;
     end;

     { TPasLLMAudioVorbisEncoderMDCT }

     // The MDCT of a block of aSize windowed samples into aSize/2 coefficients, scaled by 4/aSize so that the inverse
     // transform of the specification (without a factor) and the overlap of the windowed halves give the samples back
     TPasLLMAudioVorbisEncoderMDCT=class
      private
       fSize:TPasLLMInt32;
       fHalf:TPasLLMInt32;
       fQuarter:TPasLLMInt32;
       fFFT:TPasLLMAudioFFT;
       fInput:TPasLLMAudioFFT.TComplexValues;
       fOutput:TPasLLMAudioFFT.TComplexValues;
       fFold:TPasLLMAudioVorbisEncoderValues;
       fPreCos:TPasLLMAudioVorbisEncoderValues;
       fPreSin:TPasLLMAudioVorbisEncoderValues;
       fPostCos:TPasLLMAudioVorbisEncoderValues;
       fPostSin:TPasLLMAudioVorbisEncoderValues;
      public
       constructor Create(const aSize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Transform(const aInput,aOutput:PPasLLMDouble);
      public
       property Size:TPasLLMInt32 read fSize;
     end;

     { TPasLLMAudioVorbisEncoderBlock }

     // What belongs to one of the two sizes of blocks: the transform, the slope of the window, the posts of the floor
     // in the order of the stream with their neighbors, and the ends of the residues
     TPasLLMAudioVorbisEncoderBlock=class
      private
       fLong:boolean;
       fExponent:TPasLLMInt32;
       fSize:TPasLLMInt32;
       fHalf:TPasLLMInt32;
       fMDCT:TPasLLMAudioVorbisEncoderMDCT;
       fSlope:TPasLLMAudioVorbisEncoderValues;
       fThresholdScale:TPasLLMDouble;
       fEmphasis:TPasLLMAudioVorbisEncoderValues;
       fCutoffLine:TPasLLMInt32;
       fStereoLine:TPasLLMInt32;
       fPosts:TPasLLMInt32;
       fRangeBits:TPasLLMInt32;
       fX:TPasLLMAudioVorbisEncoderIntegers;
       fLow:TPasLLMAudioVorbisEncoderIntegers;
       fHigh:TPasLLMAudioVorbisEncoderIntegers;
       fSorted:TPasLLMAudioVorbisEncoderIntegers;
       fRegionStart:TPasLLMAudioVorbisEncoderIntegers;
       fRegionEnd:TPasLLMAudioVorbisEncoderIntegers;
       fPartitionClasses:TPasLLMAudioVorbisEncoderIntegers;
       fResidueEnd:TPasLLMAudioVorbisEncoderResidueEnds;
      public
       constructor Create(const aLong:boolean;const aExponent,aSampleRate:TPasLLMInt32;const aCutoff,aStereoPoint:TPasLLMDouble;const aSetup:TPasLLMAudioVorbisEncoderSetup); reintroduce;
       destructor Destroy; override;
     end;

     TPasLLMAudioVorbisEncoderBlocks=array[boolean] of TPasLLMAudioVorbisEncoderBlock;

     { TPasLLMAudioVorbisEncoder }

     // A writer of Ogg Vorbis into memory, see the description at the top of the unit
     TPasLLMAudioVorbisEncoder=class
      public
       const DefaultVendor='PasLLM';
             MinimumQuality=-1.0;
             MaximumQuality=10.0;
             // The kinds of the residues: a coupled pair, a single channel, the low frequency effects
             ResidueKindPair=0;
             ResidueKindSingle=1;
             ResidueKindEffects=2;
      private
       fOgg:TPasLLMOggWriter;
       fSetup:TPasLLMAudioVorbisEncoderSetup;
       fOwnsSetup:boolean;
       fStatistics:TPasLLMAudioVorbisEncoderStatistics;
       fVendor:TPasLLMUTF8String;
       fSampleRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fQuality:TPasLLMDouble;
       // What the quality asks for
       fNoiseFactor:TPasLLMDouble;
       fLowpass:TPasLLMDouble;
       fStereoPoint:TPasLLMDouble;
       fAttackRatio:TPasLLMDouble;
       fDeadzone:TPasLLMDouble;
       fNominalBitRate:TPasLLMInt32;
       fMaximumValue:TPasLLMInt32;
       // The two sizes of blocks
       fLongExponent:TPasLLMInt32;
       fShortExponent:TPasLLMInt32;
       fLongSize:TPasLLMInt32;
       fShortSize:TPasLLMInt32;
       fBlocks:TPasLLMAudioVorbisEncoderBlocks;
       // The channels: the coupled pairs, the submap of each channel, the channels and the kind of the residue of each
       // submap
       fCouplingMagnitude:TPasLLMAudioVorbisEncoderIntegers;
       fCouplingAngle:TPasLLMAudioVorbisEncoderIntegers;
       fSubmapOfChannel:TPasLLMAudioVorbisEncoderIntegers;
       fSubmapChannels:TPasLLMAudioVorbisEncoderChannelIntegers;
       fSubmapKind:TPasLLMAudioVorbisEncoderIntegers;
       // The samples given and not yet passed: from fInputStart on, fInputCount given in all
       fInput:TPasLLMAudioVorbisEncoderChannelValues;
       fInputStart:TPasLLMInt64;
       fInputCount:TPasLLMInt64;
       fLongModels:TPasLLMAudioVorbisEncoderModels;
       fShortModels:TPasLLMAudioVorbisEncoderModels;
       fModelGather:TPasLLMAudioVorbisEncoderValues;
       // The centre of the last analysis of each model of the short blocks
       fShortModelCenters:TPasLLMAudioVorbisEncoderCounts;
       fShortSlots:TPasLLMInt64;
       fFloorBits:TPasLLMInt64;
       fResidueBits:TPasLLMInt64;
       // The work of a block
       fGather:TPasLLMAudioVorbisEncoderValues;
       fWindowed:TPasLLMAudioVorbisEncoderValues;
       fCoefficients:TPasLLMAudioVorbisEncoderChannelValues;
       fFloorCurve:TPasLLMAudioVorbisEncoderChannelValues;
       fFloorTarget:TPasLLMAudioVorbisEncoderValues;
       fFloorValues:TPasLLMAudioVorbisEncoderChannelIntegers;
       fPostTarget:TPasLLMAudioVorbisEncoderIntegers;
       fFinalY:TPasLLMAudioVorbisEncoderIntegers;
       fStep2:TPasLLMAudioVorbisEncoderBooleans;
       fFloorIndex:TPasLLMAudioVorbisEncoderIntegers;
       fQuantized:TPasLLMAudioVorbisEncoderChannelIntegers;
       fUsed:TPasLLMAudioVorbisEncoderBooleans;
       fVector:TPasLLMAudioVorbisEncoderIntegers;
       fClasses:TPasLLMAudioVorbisEncoderIntegers;
       fResidual:TPasLLMAudioVorbisEncoderIntegers;
       fAttackEnergy:TPasLLMAudioVorbisEncoderValues;
       // Where the stream stands: the next slot, whether it is short, what came before
       fSlot:TPasLLMInt64;
       fSlotShort:boolean;
       fPreviousLong:boolean;
       fFixedLayout:boolean;
       fForcedShortSlot:TPasLLMInt64;
       fPackets:TPasLLMInt64;
       fFinal:boolean;
       fDone:boolean;
       fFinished:boolean;
       fTotal:TPasLLMInt64;
       fAudioBytes:TPasLLMInt64;
       fHeaderBytes:TPasLLMInt64;
       // The bytes of the packet being written, and the bits waiting for a whole byte
       fBytes:TPasLLMAudioVorbisEncoderBytes;
       fByteCount:TPasLLMInt32;
       fAccumulator:TPasLLMUInt64;
       fAccumulatorBits:TPasLLMInt32;
       procedure PutByte(const aValue:TPasLLMUInt8);
       procedure PutBits(const aValue:TPasLLMUInt32;const aCount:TPasLLMInt32);
       procedure PutString(const aValue:TPasLLMRawByteString);
       procedure PutText(const aValue:TPasLLMUTF8String);
       procedure AlignToByte;
       procedure BeginPacket;
       procedure EndPacket(const aGranule:TPasLLMInt64;const aFlush,aLast:boolean;const aAudio:boolean);
       procedure WriteCodeword(const aBook,aEntry:TPasLLMInt32);
       procedure WriteIdentificationHeader;
       procedure WriteCommentHeader(const aComments:TPasLLMAudioTagComments);
       procedure WriteBook(const aBook:TPasLLMAudioVorbisEncoderBook);
       procedure WriteFloorSetup(const aBlock:TPasLLMAudioVorbisEncoderBlock);
       procedure WriteResidueSetup(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aKind:TPasLLMInt32);
       procedure WriteMappingSetup(const aBlock:TPasLLMAudioVorbisEncoderBlock);
       procedure WriteSetupHeader;
       procedure SetupChannels;
       procedure Gather(const aChannel:TPasLLMInt32;const aStart:TPasLLMInt64;const aCount:TPasLLMInt32;const aTarget:PPasLLMDouble);
       function SlotHasAttack(const aSlot:TPasLLMInt64):boolean;
       procedure ApplyWindow(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aPreviousLong,aNextLong:boolean;const aSource,aTarget:PPasLLMDouble);
       procedure AnalyzeLongModel(const aChannel:TPasLLMInt32;const aCenter:TPasLLMInt64);
       procedure AnalyzeShortModel(const aChannel:TPasLLMInt32;const aCenter:TPasLLMInt64);
       function QuantizeValue(const aValue:TPasLLMDouble):TPasLLMInt32;
       procedure AnalyzeChannel(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aChannel:TPasLLMInt32;const aModel:TPasLLMAudioPsychoacoustics);
       procedure CoupleChannels(const aBlock:TPasLLMAudioVorbisEncoderBlock);
       procedure WriteFloor(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aChannel:TPasLLMInt32);
       function PartitionCost(const aLayout:TPasLLMAudioVorbisEncoderResidueLayout;const aClass:TPasLLMInt32;const aValues:PPasLLMAudioVorbisEncoderIntegerArray;const aCount:TPasLLMInt32):TPasLLMDouble;
       function ChooseClass(const aLayout:TPasLLMAudioVorbisEncoderResidueLayout;const aValues:PPasLLMAudioVorbisEncoderIntegerArray;const aCount:TPasLLMInt32):TPasLLMInt32;
       procedure WritePartitionPass(const aLayout:TPasLLMAudioVorbisEncoderResidueLayout;const aClass,aPass:TPasLLMInt32;const aValues:PPasLLMAudioVorbisEncoderIntegerArray;const aCount:TPasLLMInt32);
       procedure WriteResidue(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aSubmap:TPasLLMInt32);
       procedure EncodeBlock(const aLong:boolean;const aCenter:TPasLLMInt64;const aPreviousLong,aNextLong,aLast:boolean);
       procedure ProcessSlots;
       procedure DiscardInput;
      public
       // A stream of aSampleRate and aChannels (1 to 8) at aQuality from -1 to 10; aTags go into the comment header,
       // with aVendor as its vendor string (DefaultVendor where empty)
       constructor Create(const aSampleRate,aChannels:TPasLLMInt32;const aQuality:TPasLLMDouble;const aTags:TPasLLMAudioTags;
                          const aVendor:TPasLLMUTF8String=''); reintroduce;
       // The same with a setup of one's own (not taken over) and the counting of the codewords written into
       // aStatistics where it is given, as the training of the codebooks wants it
       constructor CreateWithSetup(const aSampleRate,aChannels:TPasLLMInt32;const aQuality:TPasLLMDouble;const aTags:TPasLLMAudioTags;
                                   const aSetup:TPasLLMAudioVorbisEncoderSetup;const aStatistics:TPasLLMAudioVorbisEncoderStatistics;
                                   const aVendor:TPasLLMUTF8String='');
       destructor Destroy; override;
       // aFrames frames of interleaved samples, full scale at -1 and 1
       procedure Write(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
       // The last packets, the last page with the exact count of the samples as its granule position
       procedure Finish;
       // The stream written so far
       function Output:TPasLLMUInt8DynamicArray;
       // The bit rate the scale names for a quality, as the identification header announces it
       class function NominalBitRate(const aSampleRate,aChannels:TPasLLMInt32;const aQuality:TPasLLMDouble):TPasLLMInt32; static;
       // The size of the long blocks at a rate
       class function LongBlockExponent(const aSampleRate:TPasLLMInt32):TPasLLMInt32; static;
      public
       property TotalFrames:TPasLLMInt64 read fInputCount;
       property AudioBytes:TPasLLMInt64 read fAudioBytes;
       property HeaderBytes:TPasLLMInt64 read fHeaderBytes;
       // What was written: slots of short blocks, the bits of the floors and of the residues
       property ShortSlots:TPasLLMInt64 read fShortSlots;
       property FloorBits:TPasLLMInt64 read fFloorBits;
       property ResidueBits:TPasLLMInt64 read fResidueBits;
     end;

// Decodes Ogg Vorbis, chained streams included (the links with the channel count and rate of the first one, up to
// the first that differs), into channel-major floats; false for a malformed first link or data without a stream.
function PasLLMDecodeVorbis(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;

// Encodes Ogg Vorbis of 1 to 8 channels at any rate, at aQuality on the scale of -1 (smallest) to 10 (best), 3 for
// NaN, with aTags as comments and aVendor as the vendor string (TPasLLMAudioVorbisEncoder.DefaultVendor where empty);
// false for audio it cannot take
function PasLLMEncodeVorbis(const aAudio:TPasLLMAudioSamples;const aQuality:TPasLLMDouble;const aTags:TPasLLMAudioTags;
                            out aData:TPasLLMUInt8DynamicArray;const aVendor:TPasLLMUTF8String=''):boolean;

implementation

uses PasLLM.Audio.Vorbis.Codebooks;

type TPasLLMAudioVorbisFloorTable=array[0..255] of TPasLLMDouble;

     TPasLLMAudioVorbisFloorRanges=array[0..3] of TPasLLMInt32;

     TPasLLMAudioVorbisFreeCodes=array[0..32] of TPasLLMInt64;

     TPasLLMAudioVorbisChannelFloats=array of TPasLLMFloatDynamicArray;

const VorbisPI:TPasLLMDouble=3.14159265358979323846;

      // floor1_inverse_dB_table of the specification (section 10.1)
      FloorInverseDecibels:TPasLLMAudioVorbisFloorTable=
       (
        1.0649863e-07,1.1341951e-07,1.2079015e-07,1.2863978e-07,1.3699951e-07,1.4590251e-07,1.5538408e-07,1.6548181e-07,
        1.7623575e-07,1.8768855e-07,1.9988561e-07,2.1287530e-07,2.2670913e-07,2.4144197e-07,2.5713223e-07,2.7384213e-07,
        2.9163793e-07,3.1059021e-07,3.3077411e-07,3.5226968e-07,3.7516214e-07,3.9954229e-07,4.2550680e-07,4.5315863e-07,
        4.8260743e-07,5.1396998e-07,5.4737065e-07,5.8294187e-07,6.2082472e-07,6.6116941e-07,7.0413592e-07,7.4989464e-07,
        7.9862701e-07,8.5052630e-07,9.0579828e-07,9.6466216e-07,1.0273513e-06,1.0941144e-06,1.1652161e-06,1.2409384e-06,
        1.3215816e-06,1.4074654e-06,1.4989305e-06,1.5963394e-06,1.7000785e-06,1.8105592e-06,1.9282195e-06,2.0535261e-06,
        2.1869758e-06,2.3290978e-06,2.4804557e-06,2.6416497e-06,2.8133190e-06,2.9961443e-06,3.1908506e-06,3.3982101e-06,
        3.6190449e-06,3.8542308e-06,4.1047004e-06,4.3714470e-06,4.6555282e-06,4.9580707e-06,5.2802740e-06,5.6234160e-06,
        5.9888572e-06,6.3780469e-06,6.7925283e-06,7.2339451e-06,7.7040476e-06,8.2047000e-06,8.7378876e-06,9.3057248e-06,
        9.9104632e-06,1.0554501e-05,1.1240392e-05,1.1970856e-05,1.2748789e-05,1.3577278e-05,1.4459606e-05,1.5399272e-05,
        1.6400004e-05,1.7465768e-05,1.8600792e-05,1.9809576e-05,2.1096914e-05,2.2467911e-05,2.3928002e-05,2.5482978e-05,
        2.7139006e-05,2.8902651e-05,3.0780908e-05,3.2781225e-05,3.4911534e-05,3.7180282e-05,3.9596466e-05,4.2169667e-05,
        4.4910090e-05,4.7828601e-05,5.0936773e-05,5.4246931e-05,5.7772202e-05,6.1526565e-05,6.5524908e-05,6.9783085e-05,
        7.4317983e-05,7.9147585e-05,8.4291040e-05,8.9768747e-05,9.5602426e-05,0.00010181521,0.00010843174,0.00011547824,
        0.00012298267,0.00013097477,0.00013948625,0.00014855085,0.00015820453,0.00016848555,0.00017943469,0.00019109536,
        0.00020351382,0.00021673929,0.00023082423,0.00024582449,0.00026179955,0.00027881276,0.00029693158,0.00031622787,
        0.00033677814,0.00035866388,0.00038197188,0.00040679456,0.00043323036,0.00046138411,0.00049136745,0.00052329927,
        0.00055730621,0.00059352311,0.00063209358,0.00067317058,0.00071691700,0.00076350630,0.00081312324,0.00086596457,
        0.00092223983,0.00098217216,0.0010459992,0.0011139742,0.0011863665,0.0012634633,0.0013455702,0.0014330129,
        0.0015261382,0.0016253153,0.0017309374,0.0018434235,0.0019632195,0.0020908006,0.0022266726,0.0023713743,
        0.0025254795,0.0026895994,0.0028643847,0.0030505286,0.0032487691,0.0034598925,0.0036847358,0.0039241906,
        0.0041792066,0.0044507950,0.0047400328,0.0050480668,0.0053761186,0.0057254891,0.0060975636,0.0064938176,
        0.0069158225,0.0073652516,0.0078438871,0.0083536271,0.0088964928,0.009474637,0.010090352,0.010746080,
        0.011444421,0.012188144,0.012980198,0.013823725,0.014722068,0.015678791,0.016697687,0.017782797,
        0.018938423,0.020169149,0.021479854,0.022875735,0.024362330,0.025945531,0.027631618,0.029427276,
        0.031339626,0.033376252,0.035545228,0.037855157,0.040315199,0.042935108,0.045725273,0.048696758,
        0.051861348,0.055231591,0.058820850,0.062643361,0.066714279,0.071049749,0.075666962,0.080584227,
        0.085821044,0.091398179,0.097337747,0.10366330,0.11039993,0.11757434,0.12521498,0.13335215,
        0.14201813,0.15124727,0.16107617,0.17154380,0.18269168,0.19456402,0.20720788,0.22067342,
        0.23501402,0.25028656,0.26655159,0.28387361,0.30232132,0.32196786,0.34289114,0.36517414,
        0.38890521,0.41417847,0.44109412,0.46975890,0.50028648,0.53279791,0.56742212,0.60429640,
        0.64356699,0.68538959,0.72993007,0.77736504,0.82788260,0.88168307,0.9389798,1.0
       );

      // The ranges of the posts of a floor of type 1 by its multiplier (section 7.2.3)
      FloorOneRanges:TPasLLMAudioVorbisFloorRanges=(256,128,86,64);

      // The bound of the values of the codebook vectors and of the coefficients of floors of type 0: far beyond what
      // a stream that makes sense uses, it keeps broken ones from overflowing
      VectorValueLimit:TPasLLMDouble=1e15;

      // The bound of the exponent of a value of a floor of type 0, for the same reason
      FloorZeroExponentLimit:TPasLLMDouble=30.0;

      // The scale of the exponent of a value of a floor of type 0: ln(10)/20
      FloorZeroDecibelScale:TPasLLMDouble=0.11512925;

      // The bound of an output sample, within the range of a float
      OutputLimit:TPasLLMDouble=1e30;

      // The factors of the Bark scale of floors of type 0 (section 6.2.3)
      BarkArcTangentScale:TPasLLMDouble=13.1;
      BarkArcTangentFactor:TPasLLMDouble=0.00074;
      BarkSquareScale:TPasLLMDouble=2.24;
      BarkSquareFactor:TPasLLMDouble=0.0000000185;
      BarkLinearFactor:TPasLLMDouble=0.0001;

      // The signature of the headers (section 4.2.1)
      VorbisSignature='vorbis';

// The bytes of aText from aStart on, aLength of them.
function UTF8Part(const aText:TPasLLMUTF8String;const aStart,aLength:TPasLLMSizeInt):TPasLLMUTF8String;
begin
 result:='';
 if aLength>0 then begin
  SetLength(result,aLength);
  Move(aText[aStart],result[1],aLength);
 end;
end;

// The position of the highest bit set, 1 for 1 and 0 for nought and less (section 9.2.1).
function ILog(const aValue:TPasLLMInt64):TPasLLMInt32;
var Value:TPasLLMInt64;
begin
 result:=0;
 Value:=aValue;
 while Value>0 do begin
  inc(result);
  Value:=Value shr 1;
 end;
end;

// The Y value at aX on the line between two posts, as the decoder computes it (section 9.2.6).
function RenderPoint(const aX0,aY0,aX1,aY1,aX:TPasLLMInt32):TPasLLMInt32;
var DY,ADX,ADY,Error,Offset:TPasLLMInt32;
begin
 DY:=aY1-aY0;
 ADX:=aX1-aX0;
 ADY:=abs(DY);
 Error:=ADY*(aX-aX0);
 Offset:=Error div ADX;
 if DY<0 then begin
  result:=aY0-Offset;
 end else begin
  result:=aY0+Offset;
 end;
end;

// The packed float of a codebook (section 9.2.2).
function Float32Unpack(const aValue:TPasLLMUInt32):TPasLLMDouble;
var Mantissa:TPasLLMDouble;
    Exponent:TPasLLMInt32;
begin
 Mantissa:=aValue and $1fffff;
 Exponent:=TPasLLMInt32((aValue and $7fe00000) shr 21);
 if (aValue and TPasLLMUInt32($80000000))<>0 then begin
  Mantissa:=-Mantissa;
 end;
 result:=ldexp(Mantissa,Exponent-788);
end;

// Whether aBase to the power of aExponent is at most aLimit, without overflow.
function PowerAtMost(const aBase,aExponent,aLimit:TPasLLMInt64):boolean;
var Value:TPasLLMInt64;
    Index:TPasLLMInt64;
begin
 result:=true;
 Value:=1;
 Index:=0;
 while Index<aExponent do begin
  if (aBase<>0) and (Value>(aLimit div aBase)) then begin
   result:=false;
   exit;
  end;
  Value:=Value*aBase;
  if Value>aLimit then begin
   result:=false;
   exit;
  end;
  if Value<=1 then begin
   break;
  end;
  inc(Index);
 end;
end;

// The greatest integer whose aDimensions-th power is at most aEntries (section 9.2.3).
function LookupOneValues(const aEntries,aDimensions:TPasLLMInt32):TPasLLMInt32;
var Value:TPasLLMInt64;
begin
 if (aEntries<=0) or (aDimensions<=0) then begin
  result:=0;
  exit;
 end;
 if aDimensions=1 then begin
  result:=aEntries;
  exit;
 end;
 Value:=trunc(Power(aEntries,1.0/TPasLLMDouble(aDimensions)));
 if Value<1 then begin
  Value:=1;
 end;
 while (Value>1) and (not PowerAtMost(Value,aDimensions,aEntries)) do begin
  dec(Value);
 end;
 while PowerAtMost(Value+1,aDimensions,aEntries) do begin
  inc(Value);
 end;
 result:=Value;
end;

// The line of a floor of type 1 from one post up to before the next (section 9.2.7), the values from aLimit on left
// out.
procedure DrawFloorLine(const aX0,aY0,aX1,aY1:TPasLLMInt32;const aTarget:PPasLLMInt32Array;const aLimit:TPasLLMInt32);
var DY,ADX,ADY,Base,Line,Level,Error,SY,Last:TPasLLMInt32;
begin
 DY:=aY1-aY0;
 ADX:=aX1-aX0;
 if (ADX<=0) or (aX0>=aLimit) then begin
  exit;
 end;
 ADY:=abs(DY);
 Base:=DY div ADX;
 if DY<0 then begin
  SY:=Base-1;
 end else begin
  SY:=Base+1;
 end;
 ADY:=ADY-(abs(Base)*ADX);
 Level:=aY0;
 Error:=0;
 aTarget^[aX0]:=Level;
 if aX1<aLimit then begin
  Last:=aX1-1;
 end else begin
  Last:=aLimit-1;
 end;
 for Line:=aX0+1 to Last do begin
  inc(Error,ADY);
  if Error>=ADX then begin
   dec(Error,ADX);
   inc(Level,SY);
  end else begin
   inc(Level,Base);
  end;
  aTarget^[Line]:=Level;
 end;
end;

{ TPasLLMAudioVorbisDecoder }

constructor TPasLLMAudioVorbisDecoder.Create;
begin
 inherited Create;
 fFFTs[false]:=nil;
 fFFTs[true]:=nil;
 Reset;
end;

destructor TPasLLMAudioVorbisDecoder.Destroy;
begin
 ReleaseTransforms;
 fCodebooks:=nil;
 fFloors:=nil;
 fResidues:=nil;
 fMappings:=nil;
 fModes:=nil;
 fChannelStates:=nil;
 inherited Destroy;
end;

procedure TPasLLMAudioVorbisDecoder.Reset;
begin
 fHeaders:=0;
 fChannels:=0;
 fSampleRate:=0;
 fBitRateMaximum:=0;
 fBitRateNominal:=0;
 fBitRateMinimum:=0;
 fBlockSizes[false]:=0;
 fBlockSizes[true]:=0;
 fVendor:='';
 fComments:=nil;
 fCodebooks:=nil;
 fFloors:=nil;
 fResidues:=nil;
 fMappings:=nil;
 fModes:=nil;
 fModeBits:=0;
 fPrecomputedValues:=0;
 fMaximumDimensions:=1;
 fMaximumOrder:=0;
 fHavePrevious:=false;
 fPreviousLong:=false;
 BeginPacket(nil,0);
end;

procedure TPasLLMAudioVorbisDecoder.Restart;
begin
 fHavePrevious:=false;
end;

procedure TPasLLMAudioVorbisDecoder.BeginPacket(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
begin
 fPacket:=aData;
 if assigned(fPacket) and (aSize>0) then begin
  fPacketBits:=TPasLLMInt64(aSize)*8;
 end else begin
  fPacketBits:=0;
 end;
 fPosition:=0;
 fEndOfPacket:=false;
end;

// aCount bits from 0 to 32, the lowest first (section 2.1.4); a read past the end of the packet sets the
// end-of-packet condition, returns nought, and so does every read after it (section 2.1.8)
function TPasLLMAudioVorbisDecoder.ReadBits(const aCount:TPasLLMInt32):TPasLLMUInt32;
var ByteIndex:TPasLLMSizeInt;
    Shift,Count,Index:TPasLLMInt32;
    Accumulator:TPasLLMUInt64;
begin
 if fEndOfPacket or ((fPosition+aCount)>fPacketBits) then begin
  fEndOfPacket:=true;
  fPosition:=fPacketBits;
  result:=0;
  exit;
 end;
 if aCount<=0 then begin
  result:=0;
  exit;
 end;
 ByteIndex:=TPasLLMSizeInt(fPosition shr 3);
 Shift:=TPasLLMInt32(fPosition and 7);
 Count:=((Shift+aCount)+7) shr 3;
 Accumulator:=0;
 for Index:=0 to Count-1 do begin
  Accumulator:=Accumulator or (TPasLLMUInt64(fPacket^[ByteIndex+Index]) shl (Index shl 3));
 end;
 Accumulator:=Accumulator shr Shift;
 if aCount<32 then begin
  result:=TPasLLMUInt32(Accumulator and ((TPasLLMUInt64(1) shl aCount)-1));
 end else begin
  result:=TPasLLMUInt32(Accumulator and TPasLLMUInt64($ffffffff));
 end;
 inc(fPosition,aCount);
end;

// Up to 64 bits, as two reads
function TPasLLMAudioVorbisDecoder.ReadWideBits(const aCount:TPasLLMInt32):TPasLLMUInt64;
begin
 if aCount<=32 then begin
  result:=ReadBits(aCount);
 end else begin
  result:=ReadBits(32);
  result:=result or (TPasLLMUInt64(ReadBits(aCount-32)) shl 32);
 end;
end;

// The next aCount bits (at most 32) without taking them; the caller makes sure that they are there
function TPasLLMAudioVorbisDecoder.PeekBits(const aCount:TPasLLMInt32):TPasLLMUInt32;
var ByteIndex:TPasLLMSizeInt;
    Shift,Count,Index:TPasLLMInt32;
    Accumulator:TPasLLMUInt64;
begin
 ByteIndex:=TPasLLMSizeInt(fPosition shr 3);
 Shift:=TPasLLMInt32(fPosition and 7);
 Count:=((Shift+aCount)+7) shr 3;
 Accumulator:=0;
 for Index:=0 to Count-1 do begin
  Accumulator:=Accumulator or (TPasLLMUInt64(fPacket^[ByteIndex+Index]) shl (Index shl 3));
 end;
 result:=TPasLLMUInt32((Accumulator shr Shift) and ((TPasLLMUInt64(1) shl aCount)-1));
end;

// aLength bytes of the packet as they are, empty at the end of the packet
function TPasLLMAudioVorbisDecoder.ReadText(const aLength:TPasLLMSizeInt):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
begin
 result:='';
 if (aLength<=0) or ((fPosition+(TPasLLMInt64(aLength)*8))>fPacketBits) then begin
  fEndOfPacket:=true;
  exit;
 end;
 SetLength(result,aLength);
 for Index:=1 to aLength do begin
  result[Index]:=TPasLLMRawByteChar(ReadBits(8));
 end;
end;

// The packet type and the signature "vorbis" a header begins with (section 4.2.1)
function TPasLLMAudioVorbisDecoder.ReadHeaderStart(const aType:TPasLLMInt32):boolean;
var Index:TPasLLMInt32;
begin
 result:=false;
 if TPasLLMInt32(ReadBits(8))<>aType then begin
  exit;
 end;
 for Index:=1 to length(VorbisSignature) do begin
  if ReadBits(8)<>ord(VorbisSignature[Index]) then begin
   exit;
  end;
 end;
 result:=not fEndOfPacket;
end;

// An entry read with a codebook in scalar context (section 3.3), -1 at the end of the packet
function TPasLLMAudioVorbisDecoder.DecodeEntry(const aBook:PPasLLMAudioVorbisDecoderCodebook):TPasLLMInt32;
var Code,Node:TPasLLMInt32;
begin
 result:=-1;
 if fEndOfPacket then begin
  exit;
 end;

 // A single-entry codebook sinks one bit, whichever (section 3.2.1)
 if aBook^.SingleEntry>=0 then begin
  ReadBits(1);
  if not fEndOfPacket then begin
   result:=aBook^.SingleEntry;
  end;
  exit;
 end;

 // A codebook without entries codes nothing
 if aBook^.UsedEntries<=0 then begin
  fEndOfPacket:=true;
  exit;
 end;

 // The table over the first bits, then the tree for the rest of a longer codeword
 if (fPosition+aBook^.FastBits)<=fPacketBits then begin
  Code:=aBook^.FastTable[PeekBits(aBook^.FastBits)];
  if Code>=0 then begin
   inc(fPosition,Code and 31);
   result:=Code shr 5;
   exit;
  end;
  inc(fPosition,aBook^.FastBits);
  Node:=-(Code+1);
 end else begin
  Node:=0;
 end;
 repeat
  Code:=aBook^.Tree[(Node shl 1)+TPasLLMInt32(ReadBits(1))];
  if fEndOfPacket then begin
   exit;
  end;
  if Code<0 then begin
   result:=-(Code+1);
   exit;
  end;
  if Code=0 then begin
   fEndOfPacket:=true;
   exit;
  end;
  Node:=Code;
 until false;
end;

// The vector of an entry of lookup type 1 or 2 (section 3.2.1), each value held within VectorValueLimit
procedure TPasLLMAudioVorbisDecoder.ComputeVector(const aBook:PPasLLMAudioVorbisDecoderCodebook;const aEntry:TPasLLMInt32;const aTarget:PPasLLMAudioVorbisDoubleArray);
var Index,Offset:TPasLLMInt32;
    Divisor:TPasLLMInt64;
    Last,Value:TPasLLMDouble;
begin
 Last:=0.0;
 Divisor:=1;
 for Index:=0 to aBook^.Dimensions-1 do begin
  if aBook^.LookupType=1 then begin
   Offset:=TPasLLMInt32((aEntry div Divisor) mod aBook^.LookupValues);
  end else begin
   Offset:=(aEntry*aBook^.Dimensions)+Index;
  end;
  Value:=((aBook^.Multiplicands[Offset]*aBook^.DeltaValue)+aBook^.MinimumValue)+Last;
  if Value>VectorValueLimit then begin
   Value:=VectorValueLimit;
  end else if Value<-VectorValueLimit then begin
   Value:=-VectorValueLimit;
  end;
  aTarget^[Index]:=Value;
  if aBook^.SequenceP then begin
   Last:=Value;
  end;
  if (aBook^.LookupType=1) and (Divisor<=aBook^.Entries) then begin
   Divisor:=Divisor*aBook^.LookupValues;
  end;
 end;
end;

// The vector of an entry in VQ context: computed beforehand, or now into the scratch vector
function TPasLLMAudioVorbisDecoder.EntryVector(const aBook:PPasLLMAudioVorbisDecoderCodebook;const aEntry:TPasLLMInt32):PPasLLMAudioVorbisDoubleArray;
begin
 if aBook^.Precomputed then begin
  result:=@aBook^.Vectors[aEntry*aBook^.Dimensions];
 end else begin
  ComputeVector(aBook,aEntry,@fVector[0]);
  result:=@fVector[0];
 end;
end;

// The codewords from the lengths (section 3.2.1): each used entry in order takes the lowest codeword of its length
// that is still free. The free room is kept as at most one free block of each depth, the deeper ones before the
// shallower ones; a codeword takes the block of its depth, or splits the deepest of the shallower blocks. A length
// that finds no room overspecifies the tree, room left at the end underspecifies it; both make the stream
// undecodable, except a single used entry, which has to have the length 1. The tree and the table follow.
function TPasLLMAudioVorbisDecoder.BuildHuffman(const aBook:PPasLLMAudioVorbisDecoderCodebook):boolean;
var Free:TPasLLMAudioVorbisFreeCodes;
    Entry,CodewordLength,Depth,Other,Node,Child,Bit,Nodes,MaximumLength,Index:TPasLLMInt32;
    Start:TPasLLMInt64;
    Codeword:TPasLLMUInt32;
    Found:boolean;
begin
 result:=false;
 aBook^.SingleEntry:=-1;
 aBook^.UsedEntries:=0;
 aBook^.FastBits:=0;
 aBook^.FastTable:=nil;
 aBook^.Tree:=nil;

 // The used entries and the longest codeword
 MaximumLength:=0;
 for Entry:=0 to aBook^.Entries-1 do begin
  CodewordLength:=aBook^.Lengths[Entry];
  if CodewordLength>0 then begin
   inc(aBook^.UsedEntries);
   aBook^.SingleEntry:=Entry;
   if MaximumLength<CodewordLength then begin
    MaximumLength:=CodewordLength;
   end;
  end;
 end;
 if aBook^.UsedEntries=0 then begin
  aBook^.SingleEntry:=-1;
  result:=true;
  exit;
 end;
 if aBook^.UsedEntries=1 then begin
  result:=aBook^.Lengths[aBook^.SingleEntry]=1;
  exit;
 end;
 aBook^.SingleEntry:=-1;

 // The tree, a codeword after the other
 SetLength(aBook^.Tree,aBook^.UsedEntries*2);
 for Index:=0 to length(aBook^.Tree)-1 do begin
  aBook^.Tree[Index]:=0;
 end;
 Nodes:=1;
 for Depth:=0 to 32 do begin
  Free[Depth]:=-1;
 end;
 Free[0]:=0;
 for Entry:=0 to aBook^.Entries-1 do begin
  CodewordLength:=aBook^.Lengths[Entry];
  if CodewordLength=0 then begin
   continue;
  end;

  // The lowest free codeword of the length
  if Free[CodewordLength]>=0 then begin
   Start:=Free[CodewordLength];
   Free[CodewordLength]:=-1;
  end else begin
   Depth:=CodewordLength-1;
   while (Depth>=0) and (Free[Depth]<0) do begin
    dec(Depth);
   end;
   if Depth<0 then begin
    exit;
   end;
   Start:=Free[Depth];
   Free[Depth]:=-1;
   for Other:=CodewordLength downto Depth+1 do begin
    Free[Other]:=Start+(TPasLLMInt64(1) shl (32-Other));
   end;
  end;
  Codeword:=TPasLLMUInt32(Start shr (32-CodewordLength));

  // Its path through the tree, from the highest bit on
  Node:=0;
  for Other:=CodewordLength-1 downto 1 do begin
   Bit:=TPasLLMInt32((Codeword shr Other) and 1);
   Child:=aBook^.Tree[(Node shl 1)+Bit];
   if Child=0 then begin
    if Nodes>=aBook^.UsedEntries then begin
     exit;
    end;
    Child:=Nodes;
    inc(Nodes);
    aBook^.Tree[(Node shl 1)+Bit]:=Child;
   end else if Child<0 then begin
    exit;
   end;
   Node:=Child;
  end;
  Bit:=TPasLLMInt32(Codeword and 1);
  if aBook^.Tree[(Node shl 1)+Bit]<>0 then begin
   exit;
  end;
  aBook^.Tree[(Node shl 1)+Bit]:=-(Entry+1);

 end;

 // Room left over underspecifies the tree
 for Depth:=0 to 32 do begin
  if Free[Depth]>=0 then begin
   exit;
  end;
 end;

 // The table over the first bits
 if MaximumLength<MaximumFastBits then begin
  aBook^.FastBits:=MaximumLength;
 end else begin
  aBook^.FastBits:=MaximumFastBits;
 end;
 SetLength(aBook^.FastTable,1 shl aBook^.FastBits);
 for Index:=0 to (1 shl aBook^.FastBits)-1 do begin
  Node:=0;
  Found:=false;
  for Bit:=0 to aBook^.FastBits-1 do begin
   Child:=aBook^.Tree[(Node shl 1)+((Index shr Bit) and 1)];
   if Child<0 then begin
    aBook^.FastTable[Index]:=((-(Child+1)) shl 5) or (Bit+1);
    Found:=true;
    break;
   end;
   Node:=Child;
  end;
  if not Found then begin
   aBook^.FastTable[Index]:=-(Node+1);
  end;
 end;

 result:=true;
end;

// A codebook of the setup header (section 3.2.1)
function TPasLLMAudioVorbisDecoder.ReadCodebook(const aBook:PPasLLMAudioVorbisDecoderCodebook):boolean;
var Entry,CodewordLength,Number,ValueBits,Index:TPasLLMInt32;
    Values:TPasLLMInt64;
    Ordered,Sparse:boolean;
begin
 result:=false;

 // Sync pattern, dimensions and entries
 if ReadBits(24)<>$564342 then begin
  exit;
 end;
 aBook^.Dimensions:=TPasLLMInt32(ReadBits(16));
 aBook^.Entries:=TPasLLMInt32(ReadBits(24));
 Ordered:=ReadBits(1)<>0;
 if fEndOfPacket then begin
  exit;
 end;

 // The lengths of the codewords, each entry costing at least a bit where they are not ordered
 aBook^.Lengths:=nil;
 if not Ordered then begin
  Sparse:=ReadBits(1)<>0;
  if aBook^.Entries>(fPacketBits-fPosition) then begin
   exit;
  end;
  SetLength(aBook^.Lengths,aBook^.Entries);
  for Entry:=0 to aBook^.Entries-1 do begin
   if Sparse and (ReadBits(1)=0) then begin
    aBook^.Lengths[Entry]:=0;
   end else begin
    aBook^.Lengths[Entry]:=TPasLLMUInt8(ReadBits(5)+1);
   end;
  end;
 end else begin
  SetLength(aBook^.Lengths,aBook^.Entries);
  Entry:=0;
  CodewordLength:=TPasLLMInt32(ReadBits(5))+1;
  while Entry<aBook^.Entries do begin
   if CodewordLength>32 then begin
    exit;
   end;
   Number:=TPasLLMInt32(ReadBits(ILog(aBook^.Entries-Entry)));
   if fEndOfPacket or (Number>(aBook^.Entries-Entry)) then begin
    exit;
   end;
   for Index:=Entry to (Entry+Number)-1 do begin
    aBook^.Lengths[Index]:=TPasLLMUInt8(CodewordLength);
   end;
   inc(Entry,Number);
   inc(CodewordLength);
  end;
 end;
 if fEndOfPacket then begin
  exit;
 end;

 // The lookup of the vectors
 aBook^.LookupType:=TPasLLMInt32(ReadBits(4));
 aBook^.LookupValues:=0;
 aBook^.Multiplicands:=nil;
 aBook^.Precomputed:=false;
 aBook^.Vectors:=nil;
 case aBook^.LookupType of
  0:begin
  end;
  1,2:begin
   aBook^.MinimumValue:=Float32Unpack(ReadBits(32));
   aBook^.DeltaValue:=Float32Unpack(ReadBits(32));
   ValueBits:=TPasLLMInt32(ReadBits(4))+1;
   aBook^.SequenceP:=ReadBits(1)<>0;
   if fEndOfPacket or (aBook^.Dimensions<=0) then begin
    exit;
   end;
   if aBook^.LookupType=1 then begin
    Values:=LookupOneValues(aBook^.Entries,aBook^.Dimensions);
   end else begin
    Values:=TPasLLMInt64(aBook^.Entries)*aBook^.Dimensions;
   end;
   if (Values>(high(TPasLLMInt32) shr 1)) or ((Values*ValueBits)>(fPacketBits-fPosition)) then begin
    exit;
   end;
   aBook^.LookupValues:=TPasLLMInt32(Values);
   SetLength(aBook^.Multiplicands,aBook^.LookupValues);
   for Index:=0 to aBook^.LookupValues-1 do begin
    aBook^.Multiplicands[Index]:=TPasLLMInt32(ReadBits(ValueBits));
   end;
   if aBook^.LookupValues=0 then begin
    aBook^.LookupType:=0;
   end;
  end;
  else begin
   exit;
  end;
 end;
 if fEndOfPacket then begin
  exit;
 end;

 // The tree, and the vectors where they are few enough
 if not BuildHuffman(aBook) then begin
  exit;
 end;
 if aBook^.LookupType<>0 then begin
  if fMaximumDimensions<aBook^.Dimensions then begin
   fMaximumDimensions:=aBook^.Dimensions;
  end;
  Values:=TPasLLMInt64(aBook^.Entries)*aBook^.Dimensions;
  if (fPrecomputedValues+Values)<=MaximumPrecomputedValues then begin
   inc(fPrecomputedValues,Values);
   SetLength(aBook^.Vectors,Values);
   for Entry:=0 to aBook^.Entries-1 do begin
    ComputeVector(aBook,Entry,@aBook^.Vectors[Entry*aBook^.Dimensions]);
   end;
   aBook^.Precomputed:=true;
  end;
 end;

 result:=true;
end;

// A floor of type 0 (section 6.2.1), with the Bark map of both block sizes (section 6.2.3)
function TPasLLMAudioVorbisDecoder.ReadFloorZero(const aFloor:PPasLLMAudioVorbisDecoderFloor):boolean;
var Index,Count,Value:TPasLLMInt32;
    Long:boolean;
    Book:PPasLLMAudioVorbisDecoderCodebook;
    Scale,Frequency:TPasLLMDouble;

 function BarkOf(const aFrequency:TPasLLMDouble):TPasLLMDouble;
 begin
  result:=((BarkArcTangentScale*arctan(BarkArcTangentFactor*aFrequency))+
           (BarkSquareScale*arctan(BarkSquareFactor*sqr(aFrequency))))+
          (BarkLinearFactor*aFrequency);
 end;

begin
 result:=false;
 aFloor^.Order:=TPasLLMInt32(ReadBits(8));
 aFloor^.Rate:=TPasLLMInt32(ReadBits(16));
 aFloor^.BarkMapSize:=TPasLLMInt32(ReadBits(16));
 aFloor^.AmplitudeBits:=TPasLLMInt32(ReadBits(6));
 aFloor^.AmplitudeOffset:=TPasLLMInt32(ReadBits(8));
 aFloor^.CountBooks:=TPasLLMInt32(ReadBits(4))+1;
 for Index:=0 to aFloor^.CountBooks-1 do begin
  aFloor^.Books[Index]:=TPasLLMInt32(ReadBits(8));
  if aFloor^.Books[Index]>=length(fCodebooks) then begin
   exit;
  end;
  Book:=@fCodebooks[aFloor^.Books[Index]];
  if (Book^.LookupType=0) or (Book^.Dimensions<1) then begin
   exit;
  end;
 end;
 if fEndOfPacket or (aFloor^.Order<1) or (aFloor^.Rate<1) or (aFloor^.BarkMapSize<1) then begin
  exit;
 end;
 if fMaximumOrder<aFloor^.Order then begin
  fMaximumOrder:=aFloor^.Order;
 end;

 // The map of each line onto the Bark scale, the last one -1
 for Long:=false to true do begin
  Count:=fBlockSizes[Long] shr 1;
  SetLength(aFloor^.Maps[Long],Count+1);
  Scale:=aFloor^.BarkMapSize/BarkOf(0.5*TPasLLMDouble(aFloor^.Rate));
  for Index:=0 to Count-1 do begin
   Frequency:=(TPasLLMDouble(aFloor^.Rate)*Index)/(2.0*TPasLLMDouble(Count));
   Value:=floor(BarkOf(Frequency)*Scale);
   if Value>(aFloor^.BarkMapSize-1) then begin
    Value:=aFloor^.BarkMapSize-1;
   end;
   aFloor^.Maps[Long][Index]:=Value;
  end;
  aFloor^.Maps[Long][Count]:=-1;
 end;

 result:=true;
end;

// A floor of type 1 (section 7.2.2), with the neighbors of each post (sections 9.2.4 and 9.2.5) and their order
function TPasLLMAudioVorbisDecoder.ReadFloorOne(const aFloor:PPasLLMAudioVorbisDecoderFloor):boolean;
var Index,Other,MaximumClass,ClassNumber,RangeBits,Post,Value:TPasLLMInt32;
begin
 result:=false;

 // The partitions and their classes
 aFloor^.Partitions:=TPasLLMInt32(ReadBits(5));
 MaximumClass:=-1;
 for Index:=0 to aFloor^.Partitions-1 do begin
  aFloor^.PartitionClasses[Index]:=TPasLLMInt32(ReadBits(4));
  if MaximumClass<aFloor^.PartitionClasses[Index] then begin
   MaximumClass:=aFloor^.PartitionClasses[Index];
  end;
 end;
 for ClassNumber:=0 to MaximumClass do begin
  aFloor^.ClassDimensions[ClassNumber]:=TPasLLMInt32(ReadBits(3))+1;
  aFloor^.ClassSubclasses[ClassNumber]:=TPasLLMInt32(ReadBits(2));
  aFloor^.ClassMasterbooks[ClassNumber]:=0;
  if aFloor^.ClassSubclasses[ClassNumber]<>0 then begin
   aFloor^.ClassMasterbooks[ClassNumber]:=TPasLLMInt32(ReadBits(8));
   if aFloor^.ClassMasterbooks[ClassNumber]>=length(fCodebooks) then begin
    exit;
   end;
  end;
  for Other:=0 to (1 shl aFloor^.ClassSubclasses[ClassNumber])-1 do begin
   aFloor^.SubclassBooks[ClassNumber,Other]:=TPasLLMInt32(ReadBits(8))-1;
   if aFloor^.SubclassBooks[ClassNumber,Other]>=length(fCodebooks) then begin
    exit;
   end;
  end;
 end;

 // The multiplier and the X list, at most 65 values, each one unique
 aFloor^.Multiplier:=TPasLLMInt32(ReadBits(2))+1;
 RangeBits:=TPasLLMInt32(ReadBits(4));
 aFloor^.XList[0]:=0;
 aFloor^.XList[1]:=1 shl RangeBits;
 aFloor^.CountValues:=2;
 for Index:=0 to aFloor^.Partitions-1 do begin
  ClassNumber:=aFloor^.PartitionClasses[Index];
  for Other:=0 to aFloor^.ClassDimensions[ClassNumber]-1 do begin
   if aFloor^.CountValues>=65 then begin
    exit;
   end;
   aFloor^.XList[aFloor^.CountValues]:=TPasLLMInt32(ReadBits(RangeBits));
   inc(aFloor^.CountValues);
  end;
 end;
 if fEndOfPacket then begin
  exit;
 end;
 for Index:=1 to aFloor^.CountValues-1 do begin
  for Other:=0 to Index-1 do begin
   if aFloor^.XList[Index]=aFloor^.XList[Other] then begin
    exit;
   end;
  end;
 end;

 // The neighbors of each post among the ones before it
 for Index:=2 to aFloor^.CountValues-1 do begin
  aFloor^.LowNeighbor[Index]:=0;
  aFloor^.HighNeighbor[Index]:=1;
  for Other:=0 to Index-1 do begin
   Value:=aFloor^.XList[Other];
   if (Value<aFloor^.XList[Index]) and (Value>aFloor^.XList[aFloor^.LowNeighbor[Index]]) then begin
    aFloor^.LowNeighbor[Index]:=Other;
   end;
   if (Value>aFloor^.XList[Index]) and (Value<aFloor^.XList[aFloor^.HighNeighbor[Index]]) then begin
    aFloor^.HighNeighbor[Index]:=Other;
   end;
  end;
 end;

 // The posts in the order of their positions
 for Index:=0 to aFloor^.CountValues-1 do begin
  aFloor^.Sorted[Index]:=Index;
 end;
 for Index:=1 to aFloor^.CountValues-1 do begin
  Post:=aFloor^.Sorted[Index];
  Other:=Index-1;
  while (Other>=0) and (aFloor^.XList[aFloor^.Sorted[Other]]>aFloor^.XList[Post]) do begin
   aFloor^.Sorted[Other+1]:=aFloor^.Sorted[Other];
   dec(Other);
  end;
  aFloor^.Sorted[Other+1]:=Post;
 end;

 result:=true;
end;

// A residue (section 8.6.1); every book it names needs vectors, and the classes of a classword have to fit in the
// entries of the book of the classes
function TPasLLMAudioVorbisDecoder.ReadResidue(const aResidue:PPasLLMAudioVorbisDecoderResidue):boolean;
var ClassNumber,Pass,Book,HighBits,LowBits:TPasLLMInt32;
    Cascades:TPasLLMAudioVorbisResidueCascades;
    Classbook,PassBook:PPasLLMAudioVorbisDecoderCodebook;
begin
 result:=false;
 aResidue^.ResidueBegin:=TPasLLMInt32(ReadBits(24));
 aResidue^.ResidueEnd:=TPasLLMInt32(ReadBits(24));
 aResidue^.PartitionSize:=TPasLLMInt32(ReadBits(24))+1;
 aResidue^.Classifications:=TPasLLMInt32(ReadBits(6))+1;
 aResidue^.Classbook:=TPasLLMInt32(ReadBits(8));
 if fEndOfPacket or (aResidue^.Classbook>=length(fCodebooks)) then begin
  exit;
 end;
 Classbook:=@fCodebooks[aResidue^.Classbook];
 if (Classbook^.Dimensions<1) or (not PowerAtMost(aResidue^.Classifications,Classbook^.Dimensions,Classbook^.Entries)) then begin
  exit;
 end;

 // The passes each class codes in, and their books
 FillChar(Cascades,SizeOf(Cascades),#0);
 for ClassNumber:=0 to aResidue^.Classifications-1 do begin
  HighBits:=0;
  LowBits:=TPasLLMInt32(ReadBits(3));
  if ReadBits(1)<>0 then begin
   HighBits:=TPasLLMInt32(ReadBits(5));
  end;
  Cascades[ClassNumber]:=(HighBits*8)+LowBits;
 end;
 aResidue^.LastPass:=-1;
 for ClassNumber:=0 to aResidue^.Classifications-1 do begin
  for Pass:=0 to 7 do begin
   if (Cascades[ClassNumber] and (1 shl Pass))<>0 then begin
    Book:=TPasLLMInt32(ReadBits(8));
    if Book>=length(fCodebooks) then begin
     exit;
    end;
    PassBook:=@fCodebooks[Book];
    if (PassBook^.LookupType=0) or (PassBook^.Dimensions<1) then begin
     exit;
    end;
    aResidue^.Books[ClassNumber,Pass]:=Book;
    if aResidue^.LastPass<Pass then begin
     aResidue^.LastPass:=Pass;
    end;
   end else begin
    aResidue^.Books[ClassNumber,Pass]:=-1;
   end;
  end;
 end;

 result:=not fEndOfPacket;
end;

// A mapping of type 0 (section 4.2.4)
function TPasLLMAudioVorbisDecoder.ReadMapping(const aMapping:PPasLLMAudioVorbisDecoderMapping):boolean;
var Index,Bits:TPasLLMInt32;
begin
 result:=false;
 if ReadBits(16)<>0 then begin
  exit;
 end;

 // Submaps and coupling steps, two different channels each
 if ReadBits(1)<>0 then begin
  aMapping^.Submaps:=TPasLLMInt32(ReadBits(4))+1;
 end else begin
  aMapping^.Submaps:=1;
 end;
 aMapping^.CouplingSteps:=0;
 if ReadBits(1)<>0 then begin
  aMapping^.CouplingSteps:=TPasLLMInt32(ReadBits(8))+1;
  Bits:=ILog(fChannels-1);
  for Index:=0 to aMapping^.CouplingSteps-1 do begin
   aMapping^.Magnitudes[Index]:=TPasLLMInt32(ReadBits(Bits));
   aMapping^.Angles[Index]:=TPasLLMInt32(ReadBits(Bits));
   if (aMapping^.Magnitudes[Index]=aMapping^.Angles[Index]) or
      (aMapping^.Magnitudes[Index]>=fChannels) or
      (aMapping^.Angles[Index]>=fChannels) then begin
    exit;
   end;
  end;
 end;
 if ReadBits(2)<>0 then begin
  exit;
 end;

 // The submap of each channel, the floor and the residue of each submap
 SetLength(aMapping^.Mux,fChannels);
 for Index:=0 to fChannels-1 do begin
  if aMapping^.Submaps>1 then begin
   aMapping^.Mux[Index]:=TPasLLMInt32(ReadBits(4));
   if aMapping^.Mux[Index]>=aMapping^.Submaps then begin
    exit;
   end;
  end else begin
   aMapping^.Mux[Index]:=0;
  end;
 end;
 for Index:=0 to aMapping^.Submaps-1 do begin
  ReadBits(8);
  aMapping^.SubmapFloors[Index]:=TPasLLMInt32(ReadBits(8));
  if aMapping^.SubmapFloors[Index]>=length(fFloors) then begin
   exit;
  end;
  aMapping^.SubmapResidues[Index]:=TPasLLMInt32(ReadBits(8));
  if aMapping^.SubmapResidues[Index]>=length(fResidues) then begin
   exit;
  end;
 end;

 result:=not fEndOfPacket;
end;

// The identification header (section 4.2.2)
function TPasLLMAudioVorbisDecoder.DecodeIdentificationHeader:boolean;
var Version,Rate:TPasLLMUInt32;
    Channels,Exponent0,Exponent1:TPasLLMInt32;
begin
 result:=false;
 Version:=ReadBits(32);
 Channels:=TPasLLMInt32(ReadBits(8));
 Rate:=ReadBits(32);
 fBitRateMaximum:=TPasLLMInt32(ReadBits(32));
 fBitRateNominal:=TPasLLMInt32(ReadBits(32));
 fBitRateMinimum:=TPasLLMInt32(ReadBits(32));
 Exponent0:=TPasLLMInt32(ReadBits(4));
 Exponent1:=TPasLLMInt32(ReadBits(4));
 if fEndOfPacket or (Version<>0) or (Channels<1) or (Rate<1) or (Rate>TPasLLMUInt32(high(TPasLLMInt32))) or
    (Exponent0<6) or (Exponent0>13) or (Exponent1<6) or (Exponent1>13) or (Exponent0>Exponent1) or
    (ReadBits(1)=0) then begin
  exit;
 end;
 fChannels:=Channels;
 fSampleRate:=TPasLLMInt32(Rate);
 fBlockSizes[false]:=1 shl Exponent0;
 fBlockSizes[true]:=1 shl Exponent1;
 SetupTransforms;
 result:=true;
end;

// The comment header (section 5.2.1): the vendor and the comments as far as they are there; only its start counts,
// as an end of the packet in it is not fatal (section 4.2)
function TPasLLMAudioVorbisDecoder.DecodeCommentHeader:boolean;
var VendorLength,CommentLength,Count,Index,Position,Found,Offset:TPasLLMSizeInt;
    Text:TPasLLMUTF8String;
    Comment:PPasLLMAudioTagComment;
begin
 result:=true;
 VendorLength:=ReadBits(32);
 if fEndOfPacket then begin
  exit;
 end;
 if VendorLength>0 then begin
  fVendor:=ReadText(VendorLength);
 end;
 Count:=ReadBits(32);
 if fEndOfPacket then begin
  exit;
 end;
 if Count>((fPacketBits-fPosition) div 32) then begin
  Count:=(fPacketBits-fPosition) div 32;
 end;
 SetLength(fComments,Count);
 Position:=0;
 for Index:=0 to Count-1 do begin
  CommentLength:=ReadBits(32);
  if fEndOfPacket then begin
   break;
  end;
  Text:=ReadText(CommentLength);
  if fEndOfPacket then begin
   break;
  end;

  // NAME=value, split at the first equals sign
  Found:=0;
  for Offset:=1 to length(Text) do begin
   if Text[Offset]='=' then begin
    Found:=Offset;
    break;
   end;
  end;
  Comment:=@fComments[Position];
  if Found>0 then begin
   Comment^.Name:=UTF8Part(Text,1,Found-1);
   Comment^.Value:=UTF8Part(Text,Found+1,length(Text)-Found);
  end else begin
   Comment^.Name:=Text;
   Comment^.Value:='';
  end;
  inc(Position);

 end;
 SetLength(fComments,Position);
end;

// The setup header (section 4.2.4): codebooks, time placeholders, floors, residues, mappings, modes, framing bit
function TPasLLMAudioVorbisDecoder.DecodeSetupHeader:boolean;
var Count,Index,FloorType:TPasLLMInt32;
    Floor:PPasLLMAudioVorbisDecoderFloor;
    Residue:PPasLLMAudioVorbisDecoderResidue;
    Mode:PPasLLMAudioVorbisDecoderMode;
begin
 result:=false;
 fPrecomputedValues:=0;
 fMaximumDimensions:=1;
 fMaximumOrder:=0;

 // Codebooks
 Count:=TPasLLMInt32(ReadBits(8))+1;
 SetLength(fCodebooks,Count);
 for Index:=0 to Count-1 do begin
  if not ReadCodebook(@fCodebooks[Index]) then begin
   exit;
  end;
 end;

 // The time domain placeholders, nought each
 Count:=TPasLLMInt32(ReadBits(6))+1;
 for Index:=0 to Count-1 do begin
  if ReadBits(16)<>0 then begin
   exit;
  end;
 end;

 // Floors
 Count:=TPasLLMInt32(ReadBits(6))+1;
 SetLength(fFloors,Count);
 for Index:=0 to Count-1 do begin
  FloorType:=TPasLLMInt32(ReadBits(16));
  Floor:=@fFloors[Index];
  Floor^.FloorType:=FloorType;
  case FloorType of
   0:begin
    if not ReadFloorZero(Floor) then begin
     exit;
    end;
   end;
   1:begin
    if not ReadFloorOne(Floor) then begin
     exit;
    end;
   end;
   else begin
    exit;
   end;
  end;
 end;

 // Residues
 Count:=TPasLLMInt32(ReadBits(6))+1;
 SetLength(fResidues,Count);
 for Index:=0 to Count-1 do begin
  Residue:=@fResidues[Index];
  Residue^.ResidueType:=TPasLLMInt32(ReadBits(16));
  if (Residue^.ResidueType>2) or (not ReadResidue(Residue)) then begin
   exit;
  end;
 end;

 // Mappings
 Count:=TPasLLMInt32(ReadBits(6))+1;
 SetLength(fMappings,Count);
 for Index:=0 to Count-1 do begin
  if not ReadMapping(@fMappings[Index]) then begin
   exit;
  end;
 end;

 // Modes and the framing bit
 Count:=TPasLLMInt32(ReadBits(6))+1;
 SetLength(fModes,Count);
 for Index:=0 to Count-1 do begin
  Mode:=@fModes[Index];
  Mode^.BlockFlag:=ReadBits(1)<>0;
  if (ReadBits(16)<>0) or (ReadBits(16)<>0) then begin
   exit;
  end;
  Mode^.Mapping:=TPasLLMInt32(ReadBits(8));
  if Mode^.Mapping>=length(fMappings) then begin
   exit;
  end;
 end;
 if (ReadBits(1)=0) or fEndOfPacket then begin
  exit;
 end;
 fModeBits:=ILog(Count-1);

 // The work of the packets
 SetLength(fVector,fMaximumDimensions);
 SetLength(fCosines,fMaximumOrder+1);
 result:=true;
end;

procedure TPasLLMAudioVorbisDecoder.ReleaseTransforms;
begin
 FreeAndNil(fFFTs[false]);
 FreeAndNil(fFFTs[true]);
end;

// The FFTs, turns and slopes of both block sizes, and the buffers of the channels
procedure TPasLLMAudioVorbisDecoder.SetupTransforms;
var Long:boolean;
    Size,Half,Quarter,Index,Channel:TPasLLMInt32;
    State:PPasLLMAudioVorbisDecoderChannel;
begin
 ReleaseTransforms;
 for Long:=false to true do begin
  Size:=fBlockSizes[Long];
  Half:=Size shr 1;
  Quarter:=Size shr 2;
  fFFTs[Long]:=TPasLLMAudioFFT.Create(Quarter);
  SetLength(fPreCos[Long],Quarter);
  SetLength(fPreSin[Long],Quarter);
  SetLength(fPostCos[Long],Quarter);
  SetLength(fPostSin[Long],Quarter);
  for Index:=0 to Quarter-1 do begin
   fPreCos[Long][Index]:=cos((VorbisPI*Index)/Half);
   fPreSin[Long][Index]:=sin((VorbisPI*Index)/Half);
   fPostCos[Long][Index]:=cos((VorbisPI*(TPasLLMDouble(Index)+0.25))/Half);
   fPostSin[Long][Index]:=sin((VorbisPI*(TPasLLMDouble(Index)+0.25))/Half);
  end;

  // The rising slope of the window (section 4.3.1)
  SetLength(fSlopes[Long],Half);
  for Index:=0 to Half-1 do begin
   fSlopes[Long][Index]:=sin((0.5*VorbisPI)*sqr(sin(((TPasLLMDouble(Index)+0.5)/Half)*(0.5*VorbisPI))));
  end;
 end;

 // Buffers for the long block
 Size:=fBlockSizes[true];
 Half:=Size shr 1;
 SetLength(fFFTInput,Size shr 2);
 SetLength(fFFTOutput,Size shr 2);
 SetLength(fTransform,Half);
 SetLength(fBlock,Size);
 SetLength(fFloorCurve,Half);
 SetLength(fTargets,fChannels);
 SetLength(fTargetDecode,fChannels);
 SetLength(fPartitionTargets,fChannels);
 SetLength(fPartitionDecode,fChannels);
 fChannelStates:=nil;
 SetLength(fChannelStates,fChannels);
 for Channel:=0 to fChannels-1 do begin
  State:=@fChannelStates[Channel];
  SetLength(State^.Spectrum,Half);
  SetLength(State^.Overlap,Half);
  SetLength(State^.Output,Half);
  State^.FloorUsed:=false;
  State^.DecodeResidue:=false;
 end;
 fHavePrevious:=false;
end;

function TPasLLMAudioVorbisDecoder.DecodeHeader(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;
begin
 result:=false;
 if fHeaders>=3 then begin
  exit;
 end;
 BeginPacket(aData,aSize);
 case fHeaders of
  0:begin
   result:=ReadHeaderStart(1) and DecodeIdentificationHeader;
  end;
  1:begin
   result:=ReadHeaderStart(3) and DecodeCommentHeader;
  end;
  2:begin
   result:=ReadHeaderStart(5) and DecodeSetupHeader;
  end;
  else begin
  end;
 end;
 if result then begin
  inc(fHeaders);
 end;
end;

// The floor of type 0 of a channel from the packet (section 6.2.2); false for an unused one, as also at the end of
// the packet or for a book number beyond the list
function TPasLLMAudioVorbisDecoder.DecodeFloorZero(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel):boolean;
var BookNumber,Count,Index,Entry:TPasLLMInt32;
    Amplitude:TPasLLMUInt64;
    Book:PPasLLMAudioVorbisDecoderCodebook;
    Values:PPasLLMAudioVorbisDoubleArray;
    Last,Value:TPasLLMDouble;
begin
 result:=false;
 Amplitude:=ReadWideBits(aFloor^.AmplitudeBits);
 if fEndOfPacket or (Amplitude=0) then begin
  exit;
 end;
 BookNumber:=TPasLLMInt32(ReadBits(ILog(aFloor^.CountBooks)));
 if fEndOfPacket or (BookNumber>=aFloor^.CountBooks) then begin
  exit;
 end;
 Book:=@fCodebooks[aFloor^.Books[BookNumber]];
 if length(aChannel^.Coefficients)<aFloor^.Order then begin
  SetLength(aChannel^.Coefficients,aFloor^.Order);
 end;

 // Vectors until the order is reached, each starting from the last value of the one before
 Count:=0;
 Last:=0.0;
 while Count<aFloor^.Order do begin
  Entry:=DecodeEntry(Book);
  if Entry<0 then begin
   exit;
  end;
  Values:=EntryVector(Book,Entry);
  Value:=Last;
  for Index:=0 to Book^.Dimensions-1 do begin
   Value:=Values^[Index]+Last;
   if Value>VectorValueLimit then begin
    Value:=VectorValueLimit;
   end else if Value<-VectorValueLimit then begin
    Value:=-VectorValueLimit;
   end;
   if Count<aFloor^.Order then begin
    aChannel^.Coefficients[Count]:=Value;
    inc(Count);
   end;
  end;
  Last:=Value;
 end;

 aChannel^.Amplitude:=Amplitude;
 result:=true;
end;

// The floor of type 1 of a channel from the packet (section 7.2.3); false for an unused one, as also at the end of
// the packet
function TPasLLMAudioVorbisDecoder.DecodeFloorOne(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel):boolean;
var Bits,Offset,Partition,ClassNumber,Dimensions,SubclassBits,Mask,ClassValue,Index,Book,Value:TPasLLMInt32;
begin
 result:=false;
 if ReadBits(1)=0 then begin
  exit;
 end;
 Bits:=ILog(FloorOneRanges[aFloor^.Multiplier-1]-1);
 aChannel^.FloorY[0]:=TPasLLMInt32(ReadBits(Bits));
 aChannel^.FloorY[1]:=TPasLLMInt32(ReadBits(Bits));
 Offset:=2;
 for Partition:=0 to aFloor^.Partitions-1 do begin

  // The master book picks the subclass book of each post of the partition
  ClassNumber:=aFloor^.PartitionClasses[Partition];
  Dimensions:=aFloor^.ClassDimensions[ClassNumber];
  SubclassBits:=aFloor^.ClassSubclasses[ClassNumber];
  Mask:=(1 shl SubclassBits)-1;
  ClassValue:=0;
  if SubclassBits>0 then begin
   ClassValue:=DecodeEntry(@fCodebooks[aFloor^.ClassMasterbooks[ClassNumber]]);
   if ClassValue<0 then begin
    exit;
   end;
  end;

  for Index:=0 to Dimensions-1 do begin
   Book:=aFloor^.SubclassBooks[ClassNumber,ClassValue and Mask];
   ClassValue:=ClassValue shr SubclassBits;
   if Book>=0 then begin
    Value:=DecodeEntry(@fCodebooks[Book]);
    if Value<0 then begin
     exit;
    end;
    aChannel^.FloorY[Offset+Index]:=Value;
   end else begin
    aChannel^.FloorY[Offset+Index]:=0;
   end;
  end;
  inc(Offset,Dimensions);

 end;
 result:=not fEndOfPacket;
end;

// The curve of a floor of type 0 (section 6.2.3), multiplied into the residue of the channel
procedure TPasLLMAudioVorbisDecoder.SynthesizeFloorZero(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel;const aLong:boolean;const aCount:TPasLLMInt32);
var Index,Other,Order,Value:TPasLLMInt32;
    Map:TPasLLMInt32DynamicArray;
    CosOmega,PolynomialP,PolynomialQ,Root,Exponent,Linear,Scale,Offset:TPasLLMDouble;
begin
 Map:=aFloor^.Maps[aLong];
 Order:=aFloor^.Order;
 for Index:=0 to Order-1 do begin
  fCosines[Index]:=cos(aChannel^.Coefficients[Index]);
 end;
 Offset:=aFloor^.AmplitudeOffset;
 Scale:=(aChannel^.Amplitude*Offset)/(ldexp(1.0,aFloor^.AmplitudeBits)-1.0);
 Index:=0;
 while Index<aCount do begin

  // p and q at the frequency of the map value, for an odd or an even order
  Value:=Map[Index];
  CosOmega:=cos((VorbisPI*Value)/aFloor^.BarkMapSize);
  if odd(Order) then begin
   PolynomialP:=1.0-sqr(CosOmega);
   PolynomialQ:=0.25;
   for Other:=0 to ((Order-3) div 2) do begin
    PolynomialP:=PolynomialP*(4.0*sqr(fCosines[(Other*2)+1]-CosOmega));
   end;
   for Other:=0 to ((Order-1) div 2) do begin
    PolynomialQ:=PolynomialQ*(4.0*sqr(fCosines[Other*2]-CosOmega));
   end;
  end else begin
   PolynomialP:=(1.0-CosOmega)*0.5;
   PolynomialQ:=(1.0+CosOmega)*0.5;
   for Other:=0 to ((Order-2) div 2) do begin
    PolynomialP:=PolynomialP*(4.0*sqr(fCosines[(Other*2)+1]-CosOmega));
    PolynomialQ:=PolynomialQ*(4.0*sqr(fCosines[Other*2]-CosOmega));
   end;
  end;

  // The linear value, the exponent held within its bound
  Root:=sqrt(PolynomialP+PolynomialQ);
  if Root>0.0 then begin
   Exponent:=FloorZeroDecibelScale*((Scale/Root)-Offset);
   if Exponent>FloorZeroExponentLimit then begin
    Exponent:=FloorZeroExponentLimit;
   end;
  end else begin
   Exponent:=FloorZeroExponentLimit;
  end;
  Linear:=exp(Exponent);

  // Every line of the same map value
  repeat
   aChannel^.Spectrum[Index]:=aChannel^.Spectrum[Index]*Linear;
   inc(Index);
  until (Index>=aCount) or (Map[Index]<>Value);

 end;
end;

// The curve of a floor of type 1 (section 7.2.4), multiplied into the residue of the channel; the final Y values are
// held within the range, as the specification suggests
procedure TPasLLMAudioVorbisDecoder.SynthesizeFloorOne(const aFloor:PPasLLMAudioVorbisDecoderFloor;const aChannel:PPasLLMAudioVorbisDecoderChannel;const aCount:TPasLLMInt32);
var Range,Index,LowOffset,HighOffset,Predicted,Value,HighRoom,LowRoom,Room,Post,LX,LY,HX,HY:TPasLLMInt32;
    FinalY:TPasLLMAudioVorbisFloorValues;
    Step2:TPasLLMAudioVorbisFloorFlags;
begin

 // Step 1: the amplitudes from the predictions and the wrapped differences
 Range:=FloorOneRanges[aFloor^.Multiplier-1];
 FinalY[0]:=aChannel^.FloorY[0];
 FinalY[1]:=aChannel^.FloorY[1];
 Step2[0]:=true;
 Step2[1]:=true;
 for Index:=2 to aFloor^.CountValues-1 do begin
  LowOffset:=aFloor^.LowNeighbor[Index];
  HighOffset:=aFloor^.HighNeighbor[Index];
  Predicted:=RenderPoint(aFloor^.XList[LowOffset],FinalY[LowOffset],aFloor^.XList[HighOffset],FinalY[HighOffset],aFloor^.XList[Index]);
  Value:=aChannel^.FloorY[Index];
  HighRoom:=Range-Predicted;
  LowRoom:=Predicted;
  if HighRoom<LowRoom then begin
   Room:=HighRoom*2;
  end else begin
   Room:=LowRoom*2;
  end;
  if Value<>0 then begin
   Step2[LowOffset]:=true;
   Step2[HighOffset]:=true;
   Step2[Index]:=true;
   if Value>=Room then begin
    if HighRoom>LowRoom then begin
     FinalY[Index]:=(Value-LowRoom)+Predicted;
    end else begin
     FinalY[Index]:=((Predicted-Value)+HighRoom)-1;
    end;
   end else if odd(Value) then begin
    FinalY[Index]:=Predicted-((Value+1) div 2);
   end else begin
    FinalY[Index]:=Predicted+(Value div 2);
   end;
  end else begin
   Step2[Index]:=false;
   FinalY[Index]:=Predicted;
  end;
 end;
 for Index:=0 to aFloor^.CountValues-1 do begin
  if FinalY[Index]<0 then begin
   FinalY[Index]:=0;
  end else if FinalY[Index]>=Range then begin
   FinalY[Index]:=Range-1;
  end;
 end;

 // Step 2: the lines through the posts in the order of their positions
 LX:=0;
 LY:=FinalY[aFloor^.Sorted[0]]*aFloor^.Multiplier;
 HX:=0;
 HY:=LY;
 for Index:=1 to aFloor^.CountValues-1 do begin
  Post:=aFloor^.Sorted[Index];
  if Step2[Post] then begin
   HY:=FinalY[Post]*aFloor^.Multiplier;
   HX:=aFloor^.XList[Post];
   DrawFloorLine(LX,LY,HX,HY,@fFloorCurve[0],aCount);
   LX:=HX;
   LY:=HY;
  end;
 end;
 if HX<aCount then begin
  DrawFloorLine(HX,HY,aCount,HY,@fFloorCurve[0],aCount);
 end;

 // The amplitudes of the steps, into the residue
 for Index:=0 to aCount-1 do begin
  Value:=fFloorCurve[Index];
  if Value<0 then begin
   Value:=0;
  end else if Value>255 then begin
   Value:=255;
  end;
  aChannel^.Spectrum[Index]:=aChannel^.Spectrum[Index]*FloorInverseDecibels[Value];
 end;

end;

// A partition of a residue with one book (sections 8.6.3 and 8.6.4); format 0 reads the codewords of the whole
// partition before it adds any, formats 1 and 2 add each vector as it comes. False at the end of the packet.
function TPasLLMAudioVorbisDecoder.DecodePartition(const aBook:PPasLLMAudioVorbisDecoderCodebook;const aTarget:PPasLLMAudioVorbisDoubleArray;const aOffset,aSize:TPasLLMInt32;const aInterleave:boolean):boolean;
var Dimensions,Step,Index,Other,Entry,Position:TPasLLMInt32;
    Values:PPasLLMAudioVorbisDoubleArray;
begin
 result:=false;
 Dimensions:=aBook^.Dimensions;
 if aInterleave then begin

  // Format 0: the values of a vector a step apart
  Step:=aSize div Dimensions;
  if length(fEntries)<Step then begin
   SetLength(fEntries,Step*2);
  end;
  for Index:=0 to Step-1 do begin
   Entry:=DecodeEntry(aBook);
   if Entry<0 then begin
    exit;
   end;
   fEntries[Index]:=Entry;
  end;
  for Index:=0 to Step-1 do begin
   Values:=EntryVector(aBook,fEntries[Index]);
   for Other:=0 to Dimensions-1 do begin
    aTarget^[(aOffset+Index)+(Other*Step)]:=aTarget^[(aOffset+Index)+(Other*Step)]+Values^[Other];
   end;
  end;

 end else begin

  // Formats 1 and 2: the values of a vector in order
  Position:=0;
  while Position<aSize do begin
   Entry:=DecodeEntry(aBook);
   if Entry<0 then begin
    exit;
   end;
   Values:=EntryVector(aBook,Entry);
   Other:=0;
   while (Other<Dimensions) and (Position<aSize) do begin
    aTarget^[aOffset+Position]:=aTarget^[aOffset+Position]+Values^[Other];
    inc(Position);
    inc(Other);
   end;
  end;

 end;
 result:=true;
end;

// The partitions of the vectors in fPartitionTargets (section 8.6.2): pass after pass, the classwords in the first,
// up to the end of the packet
procedure TPasLLMAudioVorbisDecoder.DecodePartitions(const aResidue:PPasLLMAudioVorbisDecoderResidue;const aVectors,aActualSize:TPasLLMInt32);
var LimitBegin,LimitEnd,PartitionSize,PartitionsToRead,ClasswordsPerCodeword,Classifications,Stride,Pass,LastPass,
    PartitionCount,Vector,Index,Temp,Book:TPasLLMInt32;
    Classbook:PPasLLMAudioVorbisDecoderCodebook;
    Interleave:boolean;
begin

 // The coded part, limited to the vectors, in whole partitions
 LimitBegin:=aResidue^.ResidueBegin;
 if LimitBegin>aActualSize then begin
  LimitBegin:=aActualSize;
 end;
 LimitEnd:=aResidue^.ResidueEnd;
 if LimitEnd>aActualSize then begin
  LimitEnd:=aActualSize;
 end;
 if LimitEnd<=LimitBegin then begin
  exit;
 end;
 PartitionSize:=aResidue^.PartitionSize;
 PartitionsToRead:=(LimitEnd-LimitBegin) div PartitionSize;
 if PartitionsToRead<=0 then begin
  exit;
 end;
 Classbook:=@fCodebooks[aResidue^.Classbook];
 ClasswordsPerCodeword:=Classbook^.Dimensions;
 Classifications:=aResidue^.Classifications;
 Stride:=PartitionsToRead+ClasswordsPerCodeword;
 if length(fClassifications)<(aVectors*Stride) then begin
  SetLength(fClassifications,aVectors*Stride);
 end;
 Interleave:=aResidue^.ResidueType=0;
 LastPass:=aResidue^.LastPass;
 if LastPass<0 then begin
  LastPass:=0;
 end;

 for Pass:=0 to LastPass do begin
  PartitionCount:=0;
  while PartitionCount<PartitionsToRead do begin

   // The classes of the next partitions of each vector
   if Pass=0 then begin
    for Vector:=0 to aVectors-1 do begin
     if fPartitionDecode[Vector] then begin
      Temp:=DecodeEntry(Classbook);
      if Temp<0 then begin
       exit;
      end;
      for Index:=ClasswordsPerCodeword-1 downto 0 do begin
       fClassifications[((Vector*Stride)+Index)+PartitionCount]:=Temp mod Classifications;
       Temp:=Temp div Classifications;
      end;
     end;
    end;
   end;

   // Those partitions with the books of their classes in this pass
   Index:=0;
   while (Index<ClasswordsPerCodeword) and (PartitionCount<PartitionsToRead) do begin
    for Vector:=0 to aVectors-1 do begin
     if fPartitionDecode[Vector] then begin
      Book:=aResidue^.Books[fClassifications[(Vector*Stride)+PartitionCount],Pass];
      if Book>=0 then begin
       if not DecodePartition(@fCodebooks[Book],fPartitionTargets[Vector],LimitBegin+(PartitionCount*PartitionSize),PartitionSize,Interleave) then begin
        exit;
       end;
      end;
     end;
    end;
    inc(PartitionCount);
    inc(Index);
   end;

  end;
 end;
end;

// The residue of the aCount vectors of a submap in fTargets, each aSize long and zeroed before (section 8.6.2);
// format 2 decodes them as one vector interleaved, where any of them is to be decoded (section 8.6.5)
procedure TPasLLMAudioVorbisDecoder.DecodeResidue(const aResidue:PPasLLMAudioVorbisDecoderResidue;const aCount,aSize:TPasLLMInt32);
var Vector,Index,Total:TPasLLMInt32;
    Any:boolean;
    Target:PPasLLMAudioVorbisDoubleArray;
begin
 if aCount<=0 then begin
  exit;
 end;
 if aResidue^.ResidueType=2 then begin

  // One vector of all channels, decoded where any of them is used, then given back to the channels
  Any:=false;
  for Vector:=0 to aCount-1 do begin
   if fTargetDecode[Vector] then begin
    Any:=true;
    break;
   end;
  end;
  if not Any then begin
   exit;
  end;
  Total:=aCount*aSize;
  if length(fInterleaved)<Total then begin
   SetLength(fInterleaved,Total);
  end;
  for Index:=0 to Total-1 do begin
   fInterleaved[Index]:=0.0;
  end;
  fPartitionTargets[0]:=@fInterleaved[0];
  fPartitionDecode[0]:=true;
  DecodePartitions(aResidue,1,Total);
  for Vector:=0 to aCount-1 do begin
   Target:=fTargets[Vector];
   for Index:=0 to aSize-1 do begin
    Target^[Index]:=fInterleaved[(Index*aCount)+Vector];
   end;
  end;

 end else begin

  // Formats 0 and 1: each vector on its own
  for Vector:=0 to aCount-1 do begin
   fPartitionTargets[Vector]:=fTargets[Vector];
   fPartitionDecode[Vector]:=fTargetDecode[Vector];
  end;
  DecodePartitions(aResidue,aCount,aSize);

 end;
end;

// The inverse MDCT of a spectrum into fBlock: the DCT-IV of the half block through a complex FFT of a quarter of it
// (the even values and the odd ones from the end as real and imaginary parts, turned before by e^(-i pi m/N) and
// after by e^(-i pi (p+1/4)/N)), then unfolded into the whole block, without a factor
procedure TPasLLMAudioVorbisDecoder.InverseTransform(const aLong:boolean;const aSpectrum:PPasLLMAudioVorbisDoubleArray);
var Size,Half,Quarter,Index:TPasLLMInt32;
    RealPart,ImaginaryPart:TPasLLMDouble;
    PreCos,PreSin,PostCos,PostSin:PPasLLMAudioVorbisDoubleArray;
begin
 Size:=fBlockSizes[aLong];
 Half:=Size shr 1;
 Quarter:=Size shr 2;
 PreCos:=@fPreCos[aLong][0];
 PreSin:=@fPreSin[aLong][0];
 PostCos:=@fPostCos[aLong][0];
 PostSin:=@fPostSin[aLong][0];

 // The DCT-IV of the spectrum
 for Index:=0 to Quarter-1 do begin
  RealPart:=aSpectrum^[Index*2];
  ImaginaryPart:=aSpectrum^[(Half-1)-(Index*2)];
  fFFTInput[Index].Real:=(RealPart*PreCos^[Index])+(ImaginaryPart*PreSin^[Index]);
  fFFTInput[Index].Imaginary:=(ImaginaryPart*PreCos^[Index])-(RealPart*PreSin^[Index]);
 end;
 fFFTs[aLong].Execute(TPasLLMAudioFFT.PComplexArray(@fFFTInput[0]),TPasLLMAudioFFT.PComplexArray(@fFFTOutput[0]),false);
 for Index:=0 to Quarter-1 do begin
  RealPart:=(fFFTOutput[Index].Real*PostCos^[Index])+(fFFTOutput[Index].Imaginary*PostSin^[Index]);
  ImaginaryPart:=(fFFTOutput[Index].Imaginary*PostCos^[Index])-(fFFTOutput[Index].Real*PostSin^[Index]);
  fTransform[Index*2]:=RealPart;
  fTransform[(Half-1)-(Index*2)]:=-ImaginaryPart;
 end;

 // The block from it: the DCT-IV values are even about -1/2 and odd about N-1/2
 for Index:=0 to Quarter-1 do begin
  fBlock[Index]:=fTransform[Quarter+Index];
 end;
 for Index:=Quarter to (Half+Quarter)-1 do begin
  fBlock[Index]:=-fTransform[((Half+Quarter)-1)-Index];
 end;
 for Index:=Half+Quarter to Size-1 do begin
  fBlock[Index]:=-fTransform[Index-(Half+Quarter)];
 end;
end;

// The window of the block in fBlock (section 4.3.1): the slopes of its own size, or for a long block next to a
// short one the slope of the short size around the quarter point, nought outside of it and one inside
procedure TPasLLMAudioVorbisDecoder.ApplyWindow(const aLong,aPreviousFlag,aNextFlag:boolean);
var Size,Half,ShortHalf,Start,Index:TPasLLMInt32;
    Slope:PPasLLMAudioVorbisDoubleArray;
begin
 Size:=fBlockSizes[aLong];
 Half:=Size shr 1;
 ShortHalf:=fBlockSizes[false] shr 1;

 // The left half
 if aLong and (not aPreviousFlag) then begin
  Slope:=@fSlopes[false][0];
  Start:=(Size shr 2)-(ShortHalf shr 1);
  for Index:=0 to Start-1 do begin
   fBlock[Index]:=0.0;
  end;
  for Index:=0 to ShortHalf-1 do begin
   fBlock[Start+Index]:=fBlock[Start+Index]*Slope^[Index];
  end;
 end else begin
  Slope:=@fSlopes[aLong][0];
  for Index:=0 to Half-1 do begin
   fBlock[Index]:=fBlock[Index]*Slope^[Index];
  end;
 end;

 // The right half
 if aLong and (not aNextFlag) then begin
  Slope:=@fSlopes[false][0];
  Start:=((Size*3) shr 2)-(ShortHalf shr 1);
  for Index:=0 to ShortHalf-1 do begin
   fBlock[Start+Index]:=fBlock[Start+Index]*Slope^[(ShortHalf-1)-Index];
  end;
  for Index:=Start+ShortHalf to Size-1 do begin
   fBlock[Index]:=0.0;
  end;
 end else begin
  Slope:=@fSlopes[aLong][0];
  for Index:=0 to Half-1 do begin
   fBlock[Half+Index]:=fBlock[Half+Index]*Slope^[(Half-1)-Index];
  end;
 end;
end;

function TPasLLMAudioVorbisDecoder.DecodeAudio(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):TPasLLMInt32;
var ModeNumber,Size,Half,Channel,Submap,Step,Index,Count,PreviousSize,PreviousHalf,Shift,Current:TPasLLMInt32;
    Long,PreviousFlag,NextFlag:boolean;
    Mode:PPasLLMAudioVorbisDecoderMode;
    Mapping:PPasLLMAudioVorbisDecoderMapping;
    Floor:PPasLLMAudioVorbisDecoderFloor;
    State,Magnitude,Angle:PPasLLMAudioVorbisDecoderChannel;
    MagnitudeValue,AngleValue,Value:TPasLLMDouble;
begin
 result:=-1;
 if fHeaders<3 then begin
  exit;
 end;
 BeginPacket(aData,aSize);

 // Packet type, mode and window flags (section 4.3.1); an end of the packet up to here passes the packet over
 if (ReadBits(1)<>0) or fEndOfPacket then begin
  exit;
 end;
 ModeNumber:=TPasLLMInt32(ReadBits(fModeBits));
 if fEndOfPacket or (ModeNumber>=length(fModes)) then begin
  exit;
 end;
 Mode:=@fModes[ModeNumber];
 Long:=Mode^.BlockFlag;
 if Long then begin
  PreviousFlag:=ReadBits(1)<>0;
  NextFlag:=ReadBits(1)<>0;
  if fEndOfPacket then begin
   exit;
  end;
 end else begin
  PreviousFlag:=false;
  NextFlag:=false;
 end;
 Size:=fBlockSizes[Long];
 Half:=Size shr 1;
 Mapping:=@fMappings[Mode^.Mapping];

 // The floor of each channel in channel order (section 4.3.2), the residue zeroed
 for Channel:=0 to fChannels-1 do begin
  State:=@fChannelStates[Channel];
  Floor:=@fFloors[Mapping^.SubmapFloors[Mapping^.Mux[Channel]]];
  if Floor^.FloorType=0 then begin
   State^.FloorUsed:=DecodeFloorZero(Floor,State);
  end else begin
   State^.FloorUsed:=DecodeFloorOne(Floor,State);
  end;
  State^.DecodeResidue:=State^.FloorUsed;
  for Index:=0 to Half-1 do begin
   State^.Spectrum[Index]:=0.0;
  end;
 end;

 // A coupled pair is decoded where one of its channels is used (section 4.3.3)
 for Step:=0 to Mapping^.CouplingSteps-1 do begin
  Magnitude:=@fChannelStates[Mapping^.Magnitudes[Step]];
  Angle:=@fChannelStates[Mapping^.Angles[Step]];
  if Magnitude^.DecodeResidue or Angle^.DecodeResidue then begin
   Magnitude^.DecodeResidue:=true;
   Angle^.DecodeResidue:=true;
  end;
 end;

 // The residues in submap order (section 4.3.4)
 for Submap:=0 to Mapping^.Submaps-1 do begin
  Count:=0;
  for Channel:=0 to fChannels-1 do begin
   if Mapping^.Mux[Channel]=Submap then begin
    State:=@fChannelStates[Channel];
    fTargets[Count]:=@State^.Spectrum[0];
    fTargetDecode[Count]:=State^.DecodeResidue;
    inc(Count);
   end;
  end;
  DecodeResidue(@fResidues[Mapping^.SubmapResidues[Submap]],Count,Half);
 end;

 // The inverse coupling, from the last step to the first (section 4.3.5)
 for Step:=Mapping^.CouplingSteps-1 downto 0 do begin
  Magnitude:=@fChannelStates[Mapping^.Magnitudes[Step]];
  Angle:=@fChannelStates[Mapping^.Angles[Step]];
  for Index:=0 to Half-1 do begin
   MagnitudeValue:=Magnitude^.Spectrum[Index];
   AngleValue:=Angle^.Spectrum[Index];
   if MagnitudeValue>0.0 then begin
    if AngleValue>0.0 then begin
     Angle^.Spectrum[Index]:=MagnitudeValue-AngleValue;
    end else begin
     Angle^.Spectrum[Index]:=MagnitudeValue;
     Magnitude^.Spectrum[Index]:=MagnitudeValue+AngleValue;
    end;
   end else begin
    if AngleValue>0.0 then begin
     Angle^.Spectrum[Index]:=MagnitudeValue+AngleValue;
    end else begin
     Angle^.Spectrum[Index]:=MagnitudeValue;
     Magnitude^.Spectrum[Index]:=MagnitudeValue-AngleValue;
    end;
   end;
  end;
 end;

 // Each channel: the floor curve times the residue (section 4.3.6), the inverse MDCT and the window (4.3.7), and
 // the overlap with the right half of the block before (4.3.8)
 if fHavePrevious then begin
  PreviousSize:=fBlockSizes[fPreviousLong];
  Count:=(PreviousSize shr 2)+(Size shr 2);
 end else begin
  PreviousSize:=Size;
  Count:=0;
 end;
 PreviousHalf:=PreviousSize shr 1;
 Shift:=(Size shr 2)-(PreviousSize shr 2);
 for Channel:=0 to fChannels-1 do begin
  State:=@fChannelStates[Channel];
  Floor:=@fFloors[Mapping^.SubmapFloors[Mapping^.Mux[Channel]]];

  // The windowed block, nought for an unused floor
  if State^.FloorUsed then begin
   if Floor^.FloorType=0 then begin
    SynthesizeFloorZero(Floor,State,Long,Half);
   end else begin
    SynthesizeFloorOne(Floor,State,Half);
   end;
   InverseTransform(Long,@State^.Spectrum[0]);
   ApplyWindow(Long,PreviousFlag,NextFlag);
  end else begin
   for Index:=0 to Size-1 do begin
    fBlock[Index]:=0.0;
   end;
  end;

  // The samples from the centre of the block before to the centre of this one
  for Index:=0 to Count-1 do begin
   if Index<PreviousHalf then begin
    Value:=State^.Overlap[Index];
   end else begin
    Value:=0.0;
   end;
   Current:=Index+Shift;
   if Current>=0 then begin
    Value:=Value+fBlock[Current];
   end;
   State^.Output[Index]:=Value;
  end;

  // The right half for the next block
  for Index:=0 to Half-1 do begin
   State^.Overlap[Index]:=fBlock[Half+Index];
  end;

 end;

 fHavePrevious:=true;
 fPreviousLong:=Long;
 result:=Count;
end;

// The frames of a link appended to the output from aStart on: the trimmed range [aSkip,aKeep) of what it decoded
// moved to aStart
procedure MoveLinkFrames(var aOutputs:TPasLLMAudioVorbisChannelFloats;const aChannels:TPasLLMInt32;const aStart,aSkip,aKeep:TPasLLMSizeInt);
var Channel:TPasLLMInt32;
begin
 if (aSkip>0) and (aKeep>aSkip) then begin
  for Channel:=0 to aChannels-1 do begin
   Move(aOutputs[Channel][aStart+aSkip],aOutputs[Channel][aStart],(aKeep-aSkip)*SizeOf(TPasLLMFloat));
  end;
 end;
end;

function PasLLMDecodeVorbis(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;
var Reader:TPasLLMOggReader;
    Decoder:TPasLLMAudioVorbisDecoder;
    Outputs:TPasLLMAudioVorbisChannelFloats;
    Link,FirstPacket,EndPacket,PacketIndex,Frames,Channel,Channels,SampleRate,Page:TPasLLMInt32;
    Total,LinkStart,LinkFrames,FirstPageFrames,PageStart,LastPageStart,Skip,Keep,Capacity,Index:TPasLLMSizeInt;
    Base,LastGranule,Granule,EndPosition:TPasLLMInt64;
    HaveBase,FirstPageDone,LinkValid:boolean;
    Source:TPasLLMAudioVorbisDoubles;
    Target:TPasLLMFloatDynamicArray;
    Value:TPasLLMDouble;
    Packet:PPasLLMOggPacket;
    PageInfo:PPasLLMOggPage;
begin
 result:=false;
 aAudio.SampleRate:=0;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 if (not assigned(aData)) or (aSize<=0) then begin
  exit;
 end;
 Outputs:=nil;
 Channels:=0;
 SampleRate:=0;
 Total:=0;
 Capacity:=0;
 try
  Reader:=TPasLLMOggReader.Create(aData,aSize,PasLLMOggCodecSignature(TPasLLMOggCodec.Vorbis),true);
  try
   Decoder:=TPasLLMAudioVorbisDecoder.Create;
   try
    for Link:=0 to Reader.CountLinks-1 do begin

     // The packets of the link and its three headers, the first link setting the channels and the rate
     FirstPacket:=Reader.Links[Link].FirstPacket;
     if (Link+1)<Reader.CountLinks then begin
      EndPacket:=Reader.Links[Link+1].FirstPacket;
     end else begin
      EndPacket:=Reader.CountPackets;
     end;
     Decoder.Reset;
     LinkValid:=(EndPacket-FirstPacket)>=3;
     PacketIndex:=FirstPacket;
     while LinkValid and (PacketIndex<(FirstPacket+3)) do begin
      LinkValid:=Decoder.DecodeHeader(Reader.PacketData(PacketIndex),Reader.Packets[PacketIndex].Size);
      inc(PacketIndex);
     end;
     if not LinkValid then begin
      if Link=0 then begin
       exit;
      end;
      break;
     end;
     if Link=0 then begin
      Channels:=Decoder.Channels;
      SampleRate:=Decoder.SampleRate;
      SetLength(Outputs,Channels);
      result:=true;
     end else if (Decoder.Channels<>Channels) or (Decoder.SampleRate<>SampleRate) then begin
      break;
     end;

     // The audio packets, each page's granule position noted where its last packet ends
     LinkStart:=Total;
     LinkFrames:=0;
     FirstPageFrames:=0;
     PageStart:=0;
     LastPageStart:=0;
     FirstPageDone:=false;
     HaveBase:=false;
     Base:=0;
     LastGranule:=-1;
     for PacketIndex:=FirstPacket+3 to EndPacket-1 do begin
      Packet:=@Reader.Packets[PacketIndex];
      Frames:=Decoder.DecodeAudio(Reader.PacketData(PacketIndex),Packet^.Size);
      if Frames>0 then begin
       if Capacity<((LinkStart+LinkFrames)+Frames) then begin
        Capacity:=(((LinkStart+LinkFrames)+Frames)*2)+4096;
        for Channel:=0 to Channels-1 do begin
         SetLength(Outputs[Channel],Capacity);
        end;
       end;
       for Channel:=0 to Channels-1 do begin
        Source:=Decoder.ChannelStates[Channel].Output;
        Target:=Outputs[Channel];
        for Index:=0 to Frames-1 do begin
         Value:=Source[Index];
         if Value>OutputLimit then begin
          Value:=OutputLimit;
         end else if Value<-OutputLimit then begin
          Value:=-OutputLimit;
         end;
         Target[(LinkStart+LinkFrames)+Index]:=Value;
        end;
       end;
       inc(LinkFrames,Frames);
      end;
      Page:=Packet^.Page;
      if ((PacketIndex+1)>=EndPacket) or (Reader.Packets[PacketIndex+1].Page<>Page) then begin
       if not FirstPageDone then begin
        FirstPageDone:=true;
        FirstPageFrames:=LinkFrames;
       end;
       PageInfo:=@Reader.Pages[Page];
       Granule:=PageInfo^.Granule;
       if Granule<>-1 then begin
        if not HaveBase then begin
         HaveBase:=true;
         if not PageInfo^.EndOfStream then begin
          Base:=Granule-LinkFrames;
         end;
        end;
        LastGranule:=Granule;
        LastPageStart:=PageStart;
       end;
       PageStart:=LinkFrames;
      end;
     end;

     // The start cut where the first page says the audio began before nought, at most by what the packets of the
     // first page return, and the end cut by the last page, at most by what the packets of that page return
     Skip:=0;
     if Base<0 then begin
      if (-Base)<FirstPageFrames then begin
       Skip:=-Base;
      end else begin
       Skip:=FirstPageFrames;
      end;
     end;
     Keep:=LinkFrames;
     if HaveBase then begin
      EndPosition:=LastGranule-Base;
      if EndPosition<Keep then begin
       if EndPosition<LastPageStart then begin
        EndPosition:=LastPageStart;
       end;
       if EndPosition<Skip then begin
        EndPosition:=Skip;
       end;
       Keep:=EndPosition;
      end;
     end;
     MoveLinkFrames(Outputs,Channels,LinkStart,Skip,Keep);
     Total:=LinkStart+(Keep-Skip);

    end;
   finally
    FreeAndNil(Decoder);
   end;
  finally
   FreeAndNil(Reader);
  end;

  // The channels one after the other
  if result then begin
   aAudio.SampleRate:=SampleRate;
   aAudio.Channels:=Channels;
   aAudio.Frames:=Total;
   SetLength(aAudio.Samples,Total*Channels);
   if Total>0 then begin
    for Channel:=0 to Channels-1 do begin
     Move(Outputs[Channel][0],aAudio.Samples[Channel*Total],Total*SizeOf(TPasLLMFloat));
    end;
   end;
  end;
 except
  result:=false;
  aAudio.SampleRate:=0;
  aAudio.Channels:=0;
  aAudio.Frames:=0;
  aAudio.Samples:=nil;
 end;
end;

type TPasLLMAudioVorbisQualityTable=array[0..11] of TPasLLMDouble;

     TPasLLMAudioVorbisSubbookCosts=array[0..7,0..7] of TPasLLMInt32;

     TPasLLMAudioVorbisPositionMarginals=array of TPasLLMAudioVorbisEncoderValues;

      // The floor in steps of two entries of the table (128 values of about 1.1 dB)
const FloorMultiplier=2;
      FloorRange=128;
      FloorValueBits=7;

      // How far above the lowest value of its part of the spectrum a post may stand, and how far from its prediction
      // it may be left, in steps of the floor
      FloorSlack=2.0;
      FloorTolerance=1;

      // The posts lie evenly on ln(1+f/FloorCorner)
      FloorCorner=300.0;

      // How far below the loudest line of a block the floor may lie at most (72 dB), a tuning that also keeps the
      // residue within the reach of the books
      LowestFloor=4000.0;

      // The band of the LFE channel
      EffectsCutoff=200.0;

      // How much more noise than the model allows a tonal partition may carry, and how much less a noisy one, in dB:
      // the model keeps 29 dB below a tone and 6 dB below noise, which gives too little to the tones and too much to
      // noise
      TonalRelief=5.0;
      NoiseTightening=5.0;

      // The emphasis of the low end in dB, and where it begins to fall off and ends
      LowEmphasis=10.0;
      EmphasisLow=200.0;
      EmphasisHigh=800.0;

      // The pieces of the attack detector: how many before one make its background, and the least energy an attack
      // must reach
      AttackHistory=16;
      AttackFloor=1e-6;

      // The quality scale from -1 to 10 in steps of one: the shift of the masking threshold in dB, the upper end of
      // the band in Hz, the stereo point in Hz, the jump of energy that makes an attack, the dead zone of the
      // rounding, and the nominal bit rate in kbit/s of a stereo stream at 44.1 kHz
      QualityNoiseOffset:TPasLLMAudioVorbisQualityTable=(11.5,7.5,5.7,3.8,2.0,0.5,-1.2,-3.9,-6.7,-9.1,-14.2,-23.7);
      QualityLowpass:TPasLLMAudioVorbisQualityTable=(13500.0,15000.0,15800.0,16500.0,17200.0,18500.0,19500.0,20500.0,21500.0,30000.0,30000.0,30000.0);
      QualityStereoPoint:TPasLLMAudioVorbisQualityTable=(3000.0,4000.0,5000.0,6000.0,6500.0,8000.0,12000.0,1e9,1e9,1e9,1e9,1e9);
      QualityAttackRatio:TPasLLMAudioVorbisQualityTable=(12.0,11.0,10.0,9.0,8.0,8.0,7.0,7.0,6.0,6.0,5.0,5.0);
      QualityDeadzone:TPasLLMAudioVorbisQualityTable=(0.65,0.62,0.60,0.58,0.56,0.55,0.54,0.53,0.52,0.51,0.50,0.50);
      QualityBitRate:TPasLLMAudioVorbisQualityTable=(45.0,64.0,80.0,96.0,112.0,128.0,160.0,192.0,224.0,256.0,320.0,500.0);

// A value of a table of the quality scale, between its steps linear.
function QualityValue(const aTable:TPasLLMAudioVorbisQualityTable;const aQuality:TPasLLMDouble):TPasLLMDouble;
var Position:TPasLLMDouble;
    Index:TPasLLMInt32;
begin
 Position:=Min(Max(aQuality,-1.0),10.0)+1.0;
 Index:=Min(Max(trunc(Position),0),10);
 result:=aTable[Index]+((aTable[Index+1]-aTable[Index])*(Position-Index));
end;

// A value of a lattice book as the 32 bits of the floats of Vorbis: sign, exponent from 788 on, and 21 bits of
// mantissa.
function Float32Pack(const aValue:TPasLLMInt32):TPasLLMUInt32;
var Mantissa:TPasLLMUInt32;
    Exponent:TPasLLMInt32;
begin
 if aValue=0 then begin
  result:=0;
  exit;
 end;
 Mantissa:=abs(aValue);
 Exponent:=788;
 while Mantissa<(TPasLLMUInt32(1) shl 20) do begin
  Mantissa:=Mantissa shl 1;
  dec(Exponent);
 end;
 while Mantissa>=(TPasLLMUInt32(1) shl 21) do begin
  Mantissa:=Mantissa shr 1;
  inc(Exponent);
 end;
 result:=(TPasLLMUInt32(Exponent) shl 21) or Mantissa;
 if aValue<0 then begin
  result:=result or TPasLLMUInt32($80000000);
 end;
end;

// The bits of a codeword in the opposite order.
function ReverseBits(const aValue:TPasLLMUInt32;const aCount:TPasLLMInt32):TPasLLMUInt32;
var Index:TPasLLMInt32;
begin
 result:=0;
 for Index:=0 to aCount-1 do begin
  if (aValue and (TPasLLMUInt32(1) shl Index))<>0 then begin
   result:=result or (TPasLLMUInt32(1) shl ((aCount-1)-Index));
  end;
 end;
end;

// The line of the floor from one post up to before the next, as the decoder draws it.
procedure RenderLine(const aX0,aY0,aX1,aY1:TPasLLMInt32;const aTarget:PPasLLMAudioVorbisEncoderIntegerArray;const aLimit:TPasLLMInt32);
var DY,ADX,ADY,Base,Line,Level,Error,SY:TPasLLMInt32;
begin
 DY:=aY1-aY0;
 ADX:=aX1-aX0;
 if ADX<=0 then begin
  exit;
 end;
 ADY:=abs(DY);
 Base:=DY div ADX;
 Line:=aX0;
 Level:=aY0;
 Error:=0;
 if DY<0 then begin
  SY:=Base-1;
 end else begin
  SY:=Base+1;
 end;
 ADY:=ADY-(abs(Base)*ADX);
 if Line<aLimit then begin
  aTarget^[Line]:=Level;
 end;
 for Line:=aX0+1 to aX1-1 do begin
  inc(Error,ADY);
  if Error>=ADX then begin
   dec(Error,ADX);
   inc(Level,SY);
  end else begin
   inc(Level,Base);
  end;
  if Line<aLimit then begin
   aTarget^[Line]:=Level;
  end;
 end;
end;

{ TPasLLMAudioVorbisEncoderSetup }

constructor TPasLLMAudioVorbisEncoderSetup.Create;
var Layout:TPasLLMInt32;
begin
 inherited Create;
 fBooks:=nil;
 fCountBooks:=0;
 fFloorClasses:=nil;
 fCountFloorClasses:=0;
 fFloorPartitions[false]:=nil;
 fFloorPartitions[true]:=nil;
 for Layout:=0 to 1 do begin
  fResidues[Layout].PartitionSize:=16;
  fResidues[Layout].Classbook:=-1;
  fResidues[Layout].Books:=nil;
  fResidues[Layout].Reach:=nil;
  fResidues[Layout].ClassCost:=nil;
  fResidues[Layout].LastPass:=0;
 end;
 fPrepared:=false;
end;

constructor TPasLLMAudioVorbisEncoderSetup.CreateTrained(const aQuality:TPasLLMDouble);
var Group,Index,Book,Offset,Total,Entry,ResidueClass,Pass,Layout,Value:TPasLLMInt32;
    Trained:boolean;
    Lengths:TPasLLMAudioVorbisEncoderBytes;
    Subbooks:TPasLLMAudioVorbisEncoderIntegers;
    Classes:TPasLLMAudioVorbisEncoderIntegers;
    Books:TPasLLMAudioVorbisEncoderIntegers;
begin
 Create;

 // The range of qualities aQuality lies in
 Group:=length(PasLLMAudioVorbisCodebookGroupQualities)-1;
 for Index:=0 to length(PasLLMAudioVorbisCodebookGroupQualities)-1 do begin
  if aQuality<PasLLMAudioVorbisCodebookGroupQualities[Index] then begin
   Group:=Index;
   break;
  end;
 end;

 // The books, with their trained lengths where the tables hold them for every entry
 Total:=0;
 for Book:=0 to length(PasLLMAudioVorbisCodebookShapes)-1 do begin
  inc(Total,PasLLMAudioVorbisCodebookShapes[Book,1]);
 end;
 Trained:=length(PasLLMAudioVorbisCodebookLengths[Group])=Total;
 Offset:=0;
 Lengths:=nil;
 for Book:=0 to length(PasLLMAudioVorbisCodebookShapes)-1 do begin
  Index:=AddBook(PasLLMAudioVorbisCodebookShapes[Book,0],PasLLMAudioVorbisCodebookShapes[Book,1],PasLLMAudioVorbisCodebookShapes[Book,2],
                 PasLLMAudioVorbisCodebookShapes[Book,3],PasLLMAudioVorbisCodebookShapes[Book,4],PasLLMAudioVorbisCodebookShapes[Book,5]);
  if Trained then begin

   // Each length a letter, A for 1
   SetLength(Lengths,PasLLMAudioVorbisCodebookShapes[Book,1]);
   for Entry:=0 to PasLLMAudioVorbisCodebookShapes[Book,1]-1 do begin
    Value:=(ord(PasLLMAudioVorbisCodebookLengths[Group][(Offset+Entry)+1])-ord('A'))+1;
    if (Value<1) or (Value>MaximumLength) then begin
     Trained:=false;
     Value:=1;
    end;
    Lengths[Entry]:=Value;
   end;

  end;
  if Trained then begin
   SetLengths(Index,Lengths);
  end else begin
   SetDefaultLengths(Index);
  end;
  inc(Offset,PasLLMAudioVorbisCodebookShapes[Book,1]);
 end;

 // The floor classes and the classes of the partitions of the two floors
 Subbooks:=nil;
 for Index:=0 to length(PasLLMAudioVorbisCodebookFloorClasses)-1 do begin
  SetLength(Subbooks,1 shl PasLLMAudioVorbisCodebookFloorClasses[Index,1]);
  for Entry:=0 to length(Subbooks)-1 do begin
   Subbooks[Entry]:=PasLLMAudioVorbisCodebookFloorClasses[Index,3+Entry];
  end;
  AddFloorClass(PasLLMAudioVorbisCodebookFloorClasses[Index,0],PasLLMAudioVorbisCodebookFloorClasses[Index,1],PasLLMAudioVorbisCodebookFloorClasses[Index,2],Subbooks);
 end;
 Classes:=nil;
 SetLength(Classes,length(PasLLMAudioVorbisCodebookLongFloor));
 for Index:=0 to length(Classes)-1 do begin
  Classes[Index]:=PasLLMAudioVorbisCodebookLongFloor[Index];
 end;
 SetFloorPartitions(true,Classes);
 SetLength(Classes,length(PasLLMAudioVorbisCodebookShortFloor));
 for Index:=0 to length(Classes)-1 do begin
  Classes[Index]:=PasLLMAudioVorbisCodebookShortFloor[Index];
 end;
 SetFloorPartitions(false,Classes);

 // The residue layouts
 Books:=nil;
 for Layout:=0 to 1 do begin
  SetLength(Books,length(PasLLMAudioVorbisCodebookResidueBooks[Layout])*8);
  for ResidueClass:=0 to length(PasLLMAudioVorbisCodebookResidueBooks[Layout])-1 do begin
   for Pass:=0 to 7 do begin
    Books[(ResidueClass*8)+Pass]:=PasLLMAudioVorbisCodebookResidueBooks[Layout,ResidueClass,Pass];
   end;
  end;
  SetResidue(Layout,PasLLMAudioVorbisCodebookResidues[Layout,0],PasLLMAudioVorbisCodebookResidues[Layout,1],Books);
 end;
 Prepare;
end;

destructor TPasLLMAudioVorbisEncoderSetup.Destroy;
begin
 fBooks:=nil;
 fFloorClasses:=nil;
 inherited Destroy;
end;

function TPasLLMAudioVorbisEncoderSetup.GetCountBooks:TPasLLMInt32;
begin
 result:=fCountBooks;
end;

function TPasLLMAudioVorbisEncoderSetup.GetBook(const aIndex:TPasLLMInt32):PPasLLMAudioVorbisEncoderBook;
begin
 result:=@fBooks[aIndex];
end;

function TPasLLMAudioVorbisEncoderSetup.AddBook(const aDimensions,aEntries,aLookup,aMinimum,aDelta,aValues:TPasLLMInt32):TPasLLMInt32;
var Book:PPasLLMAudioVorbisEncoderBook;
begin
 result:=fCountBooks;
 if fCountBooks>=length(fBooks) then begin
  SetLength(fBooks,(fCountBooks*2)+16);
 end;
 inc(fCountBooks);
 Book:=@fBooks[result];
 Book^.Dimensions:=aDimensions;
 Book^.Entries:=aEntries;
 Book^.Lookup:=aLookup;
 Book^.Minimum:=aMinimum;
 Book^.Delta:=aDelta;
 Book^.Values:=aValues;
 Book^.Lengths:=nil;
 Book^.Codewords:=nil;
 SetLength(Book^.Lengths,aEntries);
 SetLength(Book^.Codewords,aEntries);
 fPrepared:=false;
end;

procedure TPasLLMAudioVorbisEncoderSetup.SetLengths(const aBook:TPasLLMInt32;const aLengths:array of TPasLLMUInt8);
var Entry:TPasLLMInt32;
    Book:PPasLLMAudioVorbisEncoderBook;
begin
 Book:=@fBooks[aBook];
 for Entry:=0 to Book^.Entries-1 do begin
  Book^.Lengths[Entry]:=aLengths[Entry];
 end;
 fPrepared:=false;
end;

procedure TPasLLMAudioVorbisEncoderSetup.SetDefaultLengths(const aBook:TPasLLMInt32);
var Weights:TPasLLMAudioVorbisEncoderValues;
    Entry,Dimension,Rest,Value,Largest:TPasLLMInt32;
    Weight:TPasLLMDouble;
    Lengths:TPasLLMAudioVorbisEncoderBytes;
    Book:PPasLLMAudioVorbisEncoderBook;
begin
 Weights:=nil;
 Lengths:=nil;
 Book:=@fBooks[aBook];
 SetLength(Weights,Book^.Entries);
 for Entry:=0 to Book^.Entries-1 do begin
  if Book^.Lookup=1 then begin

   // A lattice: each value of each dimension less likely the larger it is
   Largest:=Max(abs(Book^.Minimum),abs(Book^.Minimum+(Book^.Delta*(Book^.Values-1))));
   Weight:=1.0;
   Rest:=Entry;
   for Dimension:=0 to Book^.Dimensions-1 do begin
    Value:=Book^.Minimum+(Book^.Delta*(Rest mod Book^.Values));
    Rest:=Rest div Book^.Values;
    Weight:=Weight*exp(-(abs(Value)/Max(1.0,0.35*Largest)));
   end;
   Weights[Entry]:=Weight;

  end else begin

   // A scalar book: small entries more likely
   Weights[Entry]:=exp(-(Entry/Max(1.0,0.15*Book^.Entries)))+1e-3;

  end;
 end;
 HuffmanLengths(Weights,MaximumLength,Lengths);
 SetLengths(aBook,Lengths);
end;

function TPasLLMAudioVorbisEncoderSetup.AddFloorClass(const aDimensions,aSubclassBits,aMasterbook:TPasLLMInt32;const aSubbooks:array of TPasLLMInt32):TPasLLMInt32;
var Index:TPasLLMInt32;
    FloorClass:PPasLLMAudioVorbisEncoderFloorClass;
begin
 result:=fCountFloorClasses;
 if fCountFloorClasses>=length(fFloorClasses) then begin
  SetLength(fFloorClasses,(fCountFloorClasses*2)+4);
 end;
 inc(fCountFloorClasses);
 FloorClass:=@fFloorClasses[result];
 FloorClass^.Dimensions:=aDimensions;
 FloorClass^.SubclassBits:=aSubclassBits;
 FloorClass^.Masterbook:=aMasterbook;
 for Index:=0 to 7 do begin
  if Index<length(aSubbooks) then begin
   FloorClass^.Subbooks[Index]:=aSubbooks[Index];
  end else begin
   FloorClass^.Subbooks[Index]:=-1;
  end;
 end;
 fPrepared:=false;
end;

procedure TPasLLMAudioVorbisEncoderSetup.SetFloorPartitions(const aLong:boolean;const aClasses:array of TPasLLMInt32);
var Index:TPasLLMInt32;
begin
 SetLength(fFloorPartitions[aLong],length(aClasses));
 for Index:=0 to length(aClasses)-1 do begin
  fFloorPartitions[aLong][Index]:=aClasses[Index];
 end;
 fPrepared:=false;
end;

procedure TPasLLMAudioVorbisEncoderSetup.SetResidue(const aLayout,aPartitionSize,aClassbook:TPasLLMInt32;const aBooks:array of TPasLLMInt32);
var ResidueClass,Pass:TPasLLMInt32;
    Residue:PPasLLMAudioVorbisEncoderResidueLayout;
begin
 Residue:=@fResidues[aLayout];
 Residue^.PartitionSize:=aPartitionSize;
 Residue^.Classbook:=aClassbook;
 SetLength(Residue^.Books,length(aBooks) div 8);
 for ResidueClass:=0 to length(Residue^.Books)-1 do begin
  for Pass:=0 to 7 do begin
   Residue^.Books[ResidueClass][Pass]:=aBooks[(ResidueClass*8)+Pass];
  end;
 end;
 fPrepared:=false;
end;

// The codewords as the specification assigns them: in the order of the entries, each the lowest one free of its
// length. The free room is kept as blocks of a power of two each, at most one of each size, the smaller ones before
// the larger ones; a codeword takes the block of its size, or splits the smallest larger one
function TPasLLMAudioVorbisEncoderSetup.AssignCodewords(var aBook:TPasLLMAudioVorbisEncoderBook):boolean;
var Free:TPasLLMAudioVorbisEncoderFreeBlocks;
    Entry,CodewordLength,Depth,Other:TPasLLMInt32;
    Start:TPasLLMInt64;
begin
 result:=false;
 if aBook.Entries=1 then begin
  aBook.Lengths[0]:=1;
  aBook.Codewords[0]:=0;
  result:=true;
  exit;
 end;
 for Depth:=0 to 32 do begin
  Free[Depth]:=-1;
 end;
 Free[0]:=0;
 for Entry:=0 to aBook.Entries-1 do begin
  CodewordLength:=aBook.Lengths[Entry];
  if (CodewordLength<1) or (CodewordLength>32) then begin
   exit;
  end;
  if Free[CodewordLength]>=0 then begin
   Start:=Free[CodewordLength];
   Free[CodewordLength]:=-1;
  end else begin
   Depth:=CodewordLength-1;
   while (Depth>=0) and (Free[Depth]<0) do begin
    dec(Depth);
   end;
   if Depth<0 then begin
    exit;
   end;
   Start:=Free[Depth];
   Free[Depth]:=-1;
   for Other:=CodewordLength downto Depth+1 do begin
    Free[Other]:=Start+(TPasLLMInt64(1) shl (32-Other));
   end;
  end;
  aBook.Codewords[Entry]:=ReverseBits(TPasLLMUInt32(Start shr (32-CodewordLength)),CodewordLength);
 end;

 // Complete: no room left
 for Depth:=0 to 32 do begin
  if Free[Depth]>=0 then begin
   exit;
  end;
 end;
 result:=true;
end;

procedure TPasLLMAudioVorbisEncoderSetup.Prepare;
var Book,Layout,ResidueClass,Pass,Index,Classes,Dimensions,Position,Rest,Digit,Entries:TPasLLMInt32;
    Reach,Largest:TPasLLMInt32;
    Probability:TPasLLMDouble;
    Marginals:TPasLLMAudioVorbisPositionMarginals;
    Residue:PPasLLMAudioVorbisEncoderResidueLayout;
    BookData:PPasLLMAudioVorbisEncoderBook;
begin

 // The lists to their counts, then the codewords
 SetLength(fBooks,fCountBooks);
 SetLength(fFloorClasses,fCountFloorClasses);
 for Book:=0 to length(fBooks)-1 do begin
  if not AssignCodewords(fBooks[Book]) then begin
   raise EPasLLMAudio.Create('Vorbis: the lengths of book '+IntToStr(Book)+' do not make a complete code');
  end;
 end;

 // What each residue class reaches and costs to name
 for Layout:=0 to 1 do begin
  Residue:=@fResidues[Layout];
  Classes:=length(Residue^.Books);
  SetLength(Residue^.Reach,Classes);
  SetLength(Residue^.ClassCost,Classes);
  Residue^.LastPass:=0;
  for ResidueClass:=0 to Classes-1 do begin
   Reach:=0;
   for Pass:=0 to 7 do begin
    Book:=Residue^.Books[ResidueClass][Pass];
    if Book>=0 then begin
     BookData:=@fBooks[Book];
     Largest:=Max(abs(BookData^.Minimum),abs(BookData^.Minimum+(BookData^.Delta*(BookData^.Values-1))));
     inc(Reach,Largest);
     Residue^.LastPass:=Max(Residue^.LastPass,Pass);
    end;
   end;
   Residue^.Reach[ResidueClass]:=Reach;
  end;

  // The cost of a class: the mean over the places in a classword of what the class costs there, from the sums of
  // the probabilities of the codewords holding it
  Book:=Residue^.Classbook;
  if (Book>=0) and (Classes>0) then begin
   BookData:=@fBooks[Book];
   Dimensions:=BookData^.Dimensions;
   Entries:=1;
   for Index:=1 to Dimensions do begin
    Entries:=Entries*Classes;
   end;
   Marginals:=nil;
   SetLength(Marginals,Dimensions);
   for Position:=0 to Dimensions-1 do begin
    SetLength(Marginals[Position],Classes);
   end;
   for Index:=0 to Min(Entries,BookData^.Entries)-1 do begin
    Probability:=Power(2.0,-BookData^.Lengths[Index]);
    Rest:=Index;
    for Position:=Dimensions-1 downto 0 do begin
     Digit:=Rest mod Classes;
     Rest:=Rest div Classes;
     Marginals[Position][Digit]:=Marginals[Position][Digit]+Probability;
    end;
   end;
   for ResidueClass:=0 to Classes-1 do begin
    Probability:=0.0;
    for Position:=0 to Dimensions-1 do begin
     Probability:=Probability-Log2(Max(Marginals[Position][ResidueClass],1e-12));
    end;
    Residue^.ClassCost[ResidueClass]:=Probability/Dimensions;
   end;
  end;

 end;
 fPrepared:=true;
end;

// Huffman's construction over two queues: the leaves sorted by their weights, the inner nodes made in the order of
// their weights; where a codeword would be longer than allowed, the weights are drawn together and the code built
// again
class procedure TPasLLMAudioVorbisEncoderSetup.HuffmanLengths(const aWeights:array of TPasLLMDouble;const aMaximumLength:TPasLLMInt32;var aLengths:TPasLLMAudioVorbisEncoderBytes);
var Count,Index,Other,Leaf,Inner,Made,Smallest,Pick,Longest:TPasLLMInt32;
    Weights,NodeWeights:TPasLLMAudioVorbisEncoderValues;
    Order,Parents,Depths:TPasLLMAudioVorbisEncoderIntegers;
    Sum,Flatten,Key:TPasLLMDouble;
    KeyIndex:TPasLLMInt32;
begin
 Count:=length(aWeights);
 SetLength(aLengths,Count);
 if Count<=0 then begin
  exit;
 end;
 if Count=1 then begin
  aLengths[0]:=1;
  exit;
 end;
 Weights:=nil;
 NodeWeights:=nil;
 Order:=nil;
 Parents:=nil;
 Depths:=nil;
 SetLength(Weights,Count);
 Sum:=0.0;
 for Index:=0 to Count-1 do begin
  Weights[Index]:=Max(aWeights[Index],1e-12);
  Sum:=Sum+Weights[Index];
 end;
 Flatten:=0.0;
 SetLength(Order,Count);
 SetLength(NodeWeights,(Count*2)-1);
 SetLength(Parents,(Count*2)-1);
 SetLength(Depths,(Count*2)-1);
 repeat

  // The leaves in the order of their weights
  for Index:=0 to Count-1 do begin
   Order[Index]:=Index;
   NodeWeights[Index]:=Weights[Index]+Flatten;
  end;
  for Index:=1 to Count-1 do begin
   KeyIndex:=Order[Index];
   Key:=NodeWeights[KeyIndex];
   Other:=Index-1;
   while (Other>=0) and (NodeWeights[Order[Other]]>Key) do begin
    Order[Other+1]:=Order[Other];
    dec(Other);
   end;
   Order[Other+1]:=KeyIndex;
  end;

  // Always the two lightest of the leaves left and the inner nodes made
  Leaf:=0;
  Inner:=Count;
  Made:=Count;
  while Made<((Count*2)-1) do begin
   NodeWeights[Made]:=0.0;
   for Pick:=0 to 1 do begin
    if (Leaf<Count) and ((Inner>=Made) or (NodeWeights[Order[Leaf]]<=NodeWeights[Inner])) then begin
     Smallest:=Order[Leaf];
     inc(Leaf);
    end else begin
     Smallest:=Inner;
     inc(Inner);
    end;
    Parents[Smallest]:=Made;
    NodeWeights[Made]:=NodeWeights[Made]+NodeWeights[Smallest];
   end;
   inc(Made);
  end;

  // The depths from the root down
  Depths[(Count*2)-2]:=0;
  for Index:=(Count*2)-3 downto 0 do begin
   Depths[Index]:=Depths[Parents[Index]]+1;
  end;
  Longest:=0;
  for Index:=0 to Count-1 do begin
   Longest:=Max(Longest,Depths[Index]);
  end;
  if Longest<=aMaximumLength then begin
   break;
  end;
  if Flatten<=0.0 then begin
   Flatten:=Sum/(Count*64.0);
  end else begin
   Flatten:=Flatten*2.0;
  end;

 until false;
 for Index:=0 to Count-1 do begin
  aLengths[Index]:=Depths[Index];
 end;
end;

{ TPasLLMAudioVorbisEncoderStatistics }

constructor TPasLLMAudioVorbisEncoderStatistics.Create(const aSetup:TPasLLMAudioVorbisEncoderSetup);
var Book:TPasLLMInt32;
begin
 inherited Create;
 fCounts:=nil;
 SetLength(fCounts,aSetup.CountBooks);
 for Book:=0 to aSetup.CountBooks-1 do begin
  SetLength(fCounts[Book],aSetup.Books[Book]^.Entries);
 end;
 Clear;
end;

destructor TPasLLMAudioVorbisEncoderStatistics.Destroy;
begin
 fCounts:=nil;
 inherited Destroy;
end;

procedure TPasLLMAudioVorbisEncoderStatistics.Clear;
var Book,Entry:TPasLLMInt32;
begin
 for Book:=0 to length(fCounts)-1 do begin
  for Entry:=0 to length(fCounts[Book])-1 do begin
   fCounts[Book][Entry]:=0;
  end;
 end;
end;

procedure TPasLLMAudioVorbisEncoderStatistics.Add(const aBook,aEntry:TPasLLMInt32);
begin
 if (aBook>=0) and (aBook<length(fCounts)) and (aEntry>=0) and (aEntry<length(fCounts[aBook])) then begin
  inc(fCounts[aBook][aEntry]);
 end;
end;

function TPasLLMAudioVorbisEncoderStatistics.Count(const aBook,aEntry:TPasLLMInt32):TPasLLMInt64;
begin
 if (aBook>=0) and (aBook<length(fCounts)) and (aEntry>=0) and (aEntry<length(fCounts[aBook])) then begin
  result:=fCounts[aBook][aEntry];
 end else begin
  result:=0;
 end;
end;

{ TPasLLMAudioVorbisEncoderMDCT }

constructor TPasLLMAudioVorbisEncoderMDCT.Create(const aSize:TPasLLMInt32);
var Index:TPasLLMInt32;
begin
 inherited Create;
 fSize:=aSize;
 fHalf:=aSize shr 1;
 fQuarter:=aSize shr 2;
 fFFT:=TPasLLMAudioFFT.Create(fQuarter);
 SetLength(fInput,fQuarter);
 SetLength(fOutput,fQuarter);
 SetLength(fFold,fHalf);
 SetLength(fPreCos,fQuarter);
 SetLength(fPreSin,fQuarter);
 SetLength(fPostCos,fQuarter);
 SetLength(fPostSin,fQuarter);
 for Index:=0 to fQuarter-1 do begin
  fPreCos[Index]:=cos((pi*Index)/fHalf);
  fPreSin[Index]:=sin((pi*Index)/fHalf);
  fPostCos[Index]:=cos((pi*(Index+0.25))/fHalf);
  fPostSin[Index]:=sin((pi*(Index+0.25))/fHalf);
 end;
end;

destructor TPasLLMAudioVorbisEncoderMDCT.Destroy;
begin
 FreeAndNil(fFFT);
 inherited Destroy;
end;

// The block in quarters a, b, c, d folded into (-c reversed - d, a - b reversed), whose DCT-IV is the MDCT; the
// DCT-IV of N values as the FFT of N/2 complex ones: the even values and the odd ones from the end as real and
// imaginary parts, turned before by e^(-i pi m/N), after by e^(-i pi (p+1/4)/N), the real parts then the even
// coefficients, the negated imaginary parts the odd ones from the end
procedure TPasLLMAudioVorbisEncoderMDCT.Transform(const aInput,aOutput:PPasLLMDouble);
var Index,Quarter,Half:TPasLLMInt32;
    Source,Target:PPasLLMAudioVorbisEncoderValueArray;
    RealPart,ImaginaryPart,Scale:TPasLLMDouble;
begin
 Source:=PPasLLMAudioVorbisEncoderValueArray(aInput);
 Target:=PPasLLMAudioVorbisEncoderValueArray(aOutput);
 Quarter:=fQuarter;
 Half:=fHalf;
 for Index:=0 to Quarter-1 do begin
  fFold[Index]:=(-Source^[((3*Quarter)-1)-Index])-Source^[(3*Quarter)+Index];
  fFold[Quarter+Index]:=Source^[Index]-Source^[((2*Quarter)-1)-Index];
 end;
 for Index:=0 to Quarter-1 do begin
  RealPart:=fFold[Index*2];
  ImaginaryPart:=fFold[(Half-1)-(Index*2)];
  fInput[Index].Real:=(RealPart*fPreCos[Index])+(ImaginaryPart*fPreSin[Index]);
  fInput[Index].Imaginary:=(ImaginaryPart*fPreCos[Index])-(RealPart*fPreSin[Index]);
 end;
 fFFT.Execute(TPasLLMAudioFFT.PComplexArray(@fInput[0]),TPasLLMAudioFFT.PComplexArray(@fOutput[0]),false);
 Scale:=2.0/Half;
 for Index:=0 to Quarter-1 do begin
  RealPart:=(fOutput[Index].Real*fPostCos[Index])+(fOutput[Index].Imaginary*fPostSin[Index]);
  ImaginaryPart:=(fOutput[Index].Imaginary*fPostCos[Index])-(fOutput[Index].Real*fPostSin[Index]);
  Target^[Index*2]:=RealPart*Scale;
  Target^[(Half-1)-(Index*2)]:=-(ImaginaryPart*Scale);
 end;
end;

{ TPasLLMAudioVorbisEncoderBlock }

constructor TPasLLMAudioVorbisEncoderBlock.Create(const aLong:boolean;const aExponent,aSampleRate:TPasLLMInt32;const aCutoff,aStereoPoint:TPasLLMDouble;const aSetup:TPasLLMAudioVorbisEncoderSetup);
var Index,Other,Count,Post,LowEnd,HighEnd,Middle,Head,Tail,Layout,Kind,LinesPerPartition,Lines,Limit:TPasLLMInt32;
    Top,Width,Frequency:TPasLLMDouble;
    Sorted,Order,QueueLow,QueueHigh:TPasLLMAudioVorbisEncoderIntegers;
    Classes:TPasLLMAudioVorbisEncoderIntegers;
begin
 inherited Create;
 fLong:=aLong;
 fExponent:=aExponent;
 fSize:=1 shl aExponent;
 fHalf:=fSize shr 1;
 fMDCT:=TPasLLMAudioVorbisEncoderMDCT.Create(fSize);

 // The rising slope of the window over half the block
 SetLength(fSlope,fHalf);
 for Index:=0 to fHalf-1 do begin
  fSlope[Index]:=sin((0.5*pi)*sqr(sin((((Index+0.5)/fHalf)*0.5)*pi)));
 end;

 // The energy of a line of the model (Hann window, FFT of the block) as one of the MDCT here: a sine of full scale
 // holds 3*Size^2/32 there and 1 here
 fThresholdScale:=32.0/(3.0*sqr(TPasLLMInt64(fSize)));

 // The low end coded finer than the model asks: by LowEmphasis dB up to 200 Hz, less and less up to 800 Hz
 SetLength(fEmphasis,fHalf);
 for Index:=0 to fHalf-1 do begin
  Frequency:=((Index+0.5)*aSampleRate)/fSize;
  if Frequency<=EmphasisLow then begin
   fEmphasis[Index]:=Power(10.0,-(LowEmphasis/10.0));
  end else if Frequency<EmphasisHigh then begin
   fEmphasis[Index]:=Power(10.0,(-(LowEmphasis*(ln(EmphasisHigh/Frequency)/ln(EmphasisHigh/EmphasisLow))))/10.0);
  end else begin
   fEmphasis[Index]:=1.0;
  end;
 end;
 Top:=Min(aCutoff,aSampleRate*0.5);
 fCutoffLine:=Min(Max(ceil((Top*fSize)/aSampleRate),1),fHalf);
 fStereoLine:=Min(Max(round((aStereoPoint*fSize)/aSampleRate),0),fHalf);

 // The posts: as many as the classes of the partitions code, evenly on ln(1+f/FloorCorner) up to the upper end of
 // the band, each on a line of its own
 Classes:=aSetup.fFloorPartitions[aLong];
 fPartitionClasses:=Copy(Classes);
 Count:=0;
 for Index:=0 to length(Classes)-1 do begin
  inc(Count,aSetup.fFloorClasses[Classes[Index]].Dimensions);
 end;
 if Count>(fHalf-2) then begin
  raise EPasLLMAudio.Create('Vorbis: more posts of the floor than lines');
 end;
 Sorted:=nil;
 SetLength(Sorted,Count+2);
 Sorted[0]:=0;
 Width:=ln(1.0+(Top/FloorCorner));
 for Index:=1 to Count do begin
  Frequency:=FloorCorner*(exp((Index*Width)/(Count+1))-1.0);
  Sorted[Index]:=round((Frequency*fSize)/aSampleRate);
 end;
 for Index:=1 to Count do begin
  if Sorted[Index]<(Sorted[Index-1]+1) then begin
   Sorted[Index]:=Sorted[Index-1]+1;
  end;
 end;
 for Index:=Count downto 1 do begin
  Limit:=(fHalf-1)-(Count-Index);
  if Sorted[Index]>Limit then begin
   Sorted[Index]:=Limit;
  end;
  if (Index<Count) and (Sorted[Index]>=Sorted[Index+1]) then begin
   Sorted[Index]:=Sorted[Index+1]-1;
  end;
 end;
 Sorted[Count+1]:=fHalf;

 // The order of the stream: by bisection, level after level
 Order:=nil;
 QueueLow:=nil;
 QueueHigh:=nil;
 SetLength(Order,Count);
 SetLength(QueueLow,Count+1);
 SetLength(QueueHigh,Count+1);
 Head:=0;
 Tail:=0;
 QueueLow[Tail]:=1;
 QueueHigh[Tail]:=Count;
 inc(Tail);
 Post:=0;
 while Head<Tail do begin
  LowEnd:=QueueLow[Head];
  HighEnd:=QueueHigh[Head];
  inc(Head);
  Middle:=(LowEnd+HighEnd) div 2;
  Order[Post]:=Middle;
  inc(Post);
  if LowEnd<Middle then begin
   QueueLow[Tail]:=LowEnd;
   QueueHigh[Tail]:=Middle-1;
   inc(Tail);
  end;
  if Middle<HighEnd then begin
   QueueLow[Tail]:=Middle+1;
   QueueHigh[Tail]:=HighEnd;
   inc(Tail);
  end;
 end;
 fPosts:=Count+2;
 fRangeBits:=aExponent-1;
 SetLength(fX,fPosts);
 fX[0]:=0;
 fX[1]:=fHalf;
 for Index:=0 to Count-1 do begin
  fX[Index+2]:=Sorted[Order[Index]];
 end;

 // The neighbors of each post among the ones before it
 SetLength(fLow,fPosts);
 SetLength(fHigh,fPosts);
 for Index:=2 to fPosts-1 do begin
  fLow[Index]:=0;
  fHigh[Index]:=1;
  for Other:=0 to Index-1 do begin
   if (fX[Other]<fX[Index]) and (fX[Other]>fX[fLow[Index]]) then begin
    fLow[Index]:=Other;
   end;
   if (fX[Other]>fX[Index]) and (fX[Other]<fX[fHigh[Index]]) then begin
    fHigh[Index]:=Other;
   end;
  end;
 end;

 // The posts in the order of their positions, and the part of the spectrum each one stands for
 SetLength(fSorted,fPosts);
 for Index:=0 to fPosts-1 do begin
  fSorted[Index]:=Index;
 end;
 for Index:=1 to fPosts-1 do begin
  Post:=fSorted[Index];
  Other:=Index-1;
  while (Other>=0) and (fX[fSorted[Other]]>fX[Post]) do begin
   fSorted[Other+1]:=fSorted[Other];
   dec(Other);
  end;
  fSorted[Other+1]:=Post;
 end;
 SetLength(fRegionStart,fPosts);
 SetLength(fRegionEnd,fPosts);
 for Index:=0 to fPosts-1 do begin
  Post:=fSorted[Index];
  if Index=0 then begin
   fRegionStart[Post]:=0;
  end else begin
   fRegionStart[Post]:=((fX[fSorted[Index-1]]+fX[Post])+1) div 2;
  end;
  if Index=(fPosts-1) then begin
   fRegionEnd[Post]:=fHalf;
  end else begin
   fRegionEnd[Post]:=((fX[Post]+fX[fSorted[Index+1]])+1) div 2;
  end;
  if (Post<>1) and (fRegionEnd[Post]>fCutoffLine) then begin
   fRegionEnd[Post]:=Max(fCutoffLine,fX[Post]+1);
  end;
  fRegionStart[Post]:=Min(fRegionStart[Post],fHalf-1);
  fRegionEnd[Post]:=Min(Max(fRegionEnd[Post],fRegionStart[Post]+1),fHalf);
 end;

 // The ends of the residues of a pair, a single channel and the LFE channel, whole partitions each
 for Kind:=0 to 2 do begin
  if Kind=TPasLLMAudioVorbisEncoder.ResidueKindPair then begin
   Layout:=TPasLLMAudioVorbisEncoderSetup.ResidueLayoutPair;
   LinesPerPartition:=Max(1,aSetup.fResidues[Layout].PartitionSize div 2);
  end else begin
   Layout:=TPasLLMAudioVorbisEncoderSetup.ResidueLayoutSingle;
   LinesPerPartition:=Max(1,aSetup.fResidues[Layout].PartitionSize);
  end;
  if Kind=TPasLLMAudioVorbisEncoder.ResidueKindEffects then begin
   Lines:=Min(Max(ceil((EffectsCutoff*fSize)/aSampleRate),1),fCutoffLine);
  end else begin
   Lines:=fCutoffLine;
  end;
  Lines:=(((Lines+LinesPerPartition)-1) div LinesPerPartition)*LinesPerPartition;
  while Lines>fHalf do begin
   dec(Lines,LinesPerPartition);
  end;
  Lines:=Max(Lines,0);
  if Kind=TPasLLMAudioVorbisEncoder.ResidueKindPair then begin
   fResidueEnd[Kind]:=Lines*2;
  end else begin
   fResidueEnd[Kind]:=Lines;
  end;
 end;
end;

destructor TPasLLMAudioVorbisEncoderBlock.Destroy;
begin
 FreeAndNil(fMDCT);
 inherited Destroy;
end;

{ TPasLLMAudioVorbisEncoder }

constructor TPasLLMAudioVorbisEncoder.Create(const aSampleRate,aChannels:TPasLLMInt32;const aQuality:TPasLLMDouble;const aTags:TPasLLMAudioTags;
                                             const aVendor:TPasLLMUTF8String);
begin
 CreateWithSetup(aSampleRate,aChannels,aQuality,aTags,nil,nil,aVendor);
end;

constructor TPasLLMAudioVorbisEncoder.CreateWithSetup(const aSampleRate,aChannels:TPasLLMInt32;const aQuality:TPasLLMDouble;const aTags:TPasLLMAudioTags;
                                                      const aSetup:TPasLLMAudioVorbisEncoderSetup;const aStatistics:TPasLLMAudioVorbisEncoderStatistics;
                                                      const aVendor:TPasLLMUTF8String);
var Channel,Layout,ResidueClass,Index,Posts,PartitionSize:TPasLLMInt32;
    Serial:TPasLLMUInt32;
    Comments:TPasLLMAudioTagComments;
    Text:TPasLLMUInt8DynamicArray;
    TextLength:TPasLLMInt32;

 // The bytes of a string appended to Text
 procedure AddText(const aValue:TPasLLMRawByteString);
 var TextIndex:TPasLLMInt32;
 begin
  if (TextLength+length(aValue))>length(Text) then begin
   SetLength(Text,((TextLength+length(aValue))*2)+64);
  end;
  for TextIndex:=1 to length(aValue) do begin
   Text[TextLength]:=ord(aValue[TextIndex]);
   inc(TextLength);
  end;
 end;

 procedure AddUTF8(const aValue:TPasLLMUTF8String);
 var TextIndex:TPasLLMInt32;
 begin
  if (TextLength+length(aValue))>length(Text) then begin
   SetLength(Text,((TextLength+length(aValue))*2)+64);
  end;
  for TextIndex:=1 to length(aValue) do begin
   Text[TextLength]:=ord(aValue[TextIndex]);
   inc(TextLength);
  end;
 end;

begin
 inherited Create;
 if (aChannels<1) or (aChannels>8) then begin
  raise EPasLLMAudio.Create('Vorbis: 1 to 8 channels');
 end;
 if aSampleRate<1 then begin
  raise EPasLLMAudio.Create('Vorbis: a sample rate of at least 1 Hz');
 end;
 fSampleRate:=aSampleRate;
 fChannels:=aChannels;
 if IsNan(aQuality) then begin
  fQuality:=3.0;
 end else begin
  fQuality:=Min(Max(aQuality,MinimumQuality),MaximumQuality);
 end;
 if length(aVendor)>0 then begin
  fVendor:=aVendor;
 end else begin
  fVendor:=DefaultVendor;
 end;

 // What the quality asks for
 fNoiseFactor:=12.0*Power(10.0,QualityValue(QualityNoiseOffset,fQuality)/10.0);
 fLowpass:=QualityValue(QualityLowpass,fQuality);
 fStereoPoint:=QualityValue(QualityStereoPoint,fQuality);
 fAttackRatio:=QualityValue(QualityAttackRatio,fQuality);
 fDeadzone:=QualityValue(QualityDeadzone,fQuality);
 fNominalBitRate:=NominalBitRate(fSampleRate,fChannels,fQuality);

 // The setup: the trained one, or the one given
 fStatistics:=aStatistics;
 if assigned(aSetup) then begin
  fSetup:=aSetup;
  fOwnsSetup:=false;
 end else begin
  fSetup:=TPasLLMAudioVorbisEncoderSetup.CreateTrained(fQuality);
  fOwnsSetup:=true;
 end;
 if not fSetup.fPrepared then begin
  fSetup.Prepare;
 end;
 fMaximumValue:=1;
 for Layout:=0 to 1 do begin
  for ResidueClass:=0 to length(fSetup.fResidues[Layout].Reach)-1 do begin
   fMaximumValue:=Max(fMaximumValue,fSetup.fResidues[Layout].Reach[ResidueClass]);
  end;
 end;
 fMaximumValue:=fMaximumValue shr 1;

 // The two sizes of blocks
 fLongExponent:=LongBlockExponent(fSampleRate);
 fShortExponent:=fLongExponent-3;
 fLongSize:=1 shl fLongExponent;
 fShortSize:=1 shl fShortExponent;
 fBlocks[false]:=TPasLLMAudioVorbisEncoderBlock.Create(false,fShortExponent,fSampleRate,fLowpass,fStereoPoint,fSetup);
 fBlocks[true]:=TPasLLMAudioVorbisEncoderBlock.Create(true,fLongExponent,fSampleRate,fLowpass,fStereoPoint,fSetup);
 SetupChannels;

 // The room of the work
 fInput:=nil;
 fLongModels:=nil;
 fShortModels:=nil;
 fCoefficients:=nil;
 fFloorCurve:=nil;
 fFloorValues:=nil;
 fQuantized:=nil;
 SetLength(fInput,fChannels);
 SetLength(fLongModels,fChannels);
 SetLength(fShortModels,fChannels);
 SetLength(fCoefficients,fChannels);
 SetLength(fFloorCurve,fChannels);
 SetLength(fFloorValues,fChannels);
 SetLength(fQuantized,fChannels);
 SetLength(fUsed,fChannels);
 Posts:=Max(fBlocks[false].fPosts,fBlocks[true].fPosts);
 SetLength(fShortModelCenters,fChannels);
 for Channel:=0 to fChannels-1 do begin
  fShortModelCenters[Channel]:=Low(TPasLLMInt64);
  SetLength(fInput[Channel],fLongSize*8);
  fLongModels[Channel]:=TPasLLMAudioPsychoacoustics.Create(fSampleRate,fLongSize);
  fShortModels[Channel]:=TPasLLMAudioPsychoacoustics.Create(fSampleRate,fShortSize);
  SetLength(fCoefficients[Channel],fLongSize shr 1);
  SetLength(fFloorCurve[Channel],fLongSize shr 1);
  SetLength(fFloorValues[Channel],Posts);
  SetLength(fQuantized[Channel],fLongSize shr 1);
 end;
 SetLength(fGather,fLongSize);
 SetLength(fModelGather,fLongSize);
 SetLength(fWindowed,fLongSize);
 SetLength(fFloorTarget,fLongSize shr 1);
 SetLength(fPostTarget,Posts);
 SetLength(fFinalY,Posts);
 SetLength(fStep2,Posts);
 SetLength(fFloorIndex,fLongSize shr 1);
 SetLength(fVector,fLongSize);
 SetLength(fClasses,fLongSize);
 PartitionSize:=Max(fSetup.fResidues[0].PartitionSize,fSetup.fResidues[1].PartitionSize);
 SetLength(fResidual,PartitionSize);
 SetLength(fAttackEnergy,256);
 fInputStart:=0;
 fInputCount:=0;
 fSlot:=0;
 fSlotShort:=false;
 fPreviousLong:=true;
 fFixedLayout:=false;
 fForcedShortSlot:=-1;
 fPackets:=0;
 fShortSlots:=0;
 fFloorBits:=0;
 fResidueBits:=0;
 fFinal:=false;
 fDone:=false;
 fFinished:=false;
 fTotal:=0;
 fAudioBytes:=0;
 fHeaderBytes:=0;
 fBytes:=nil;
 SetLength(fBytes,65536);
 fByteCount:=0;
 fAccumulator:=0;
 fAccumulatorBits:=0;

 // The serial number of the stream from what it holds, so that the same input makes the same file
 Comments:=PasLLMAudioTagsComments(aTags);
 Text:=nil;
 TextLength:=0;
 AddText(TPasLLMRawByteString(IntToStr(fSampleRate)));
 AddText('/');
 AddText(TPasLLMRawByteString(IntToStr(fChannels)));
 AddText('/');
 AddText(TPasLLMRawByteString(FloatToStr(fQuality,TFormatSettings.Invariant)));
 for Index:=0 to length(Comments)-1 do begin
  AddUTF8(Comments[Index].Name);
  AddText('=');
  AddUTF8(Comments[Index].Value);
 end;
 Serial:=TPasLLMOggWriter.CRC32(@Text[0],TextLength,TPasLLMUInt32($5a3c96e1));
 fOgg:=TPasLLMOggWriter.Create(Serial);

 // The three headers: the identification alone on its page, the comments and the setup flushed behind
 WriteIdentificationHeader;
 WriteCommentHeader(Comments);
 WriteSetupHeader;
end;

destructor TPasLLMAudioVorbisEncoder.Destroy;
var Channel:TPasLLMInt32;
begin
 FreeAndNil(fOgg);
 for Channel:=0 to length(fLongModels)-1 do begin
  FreeAndNil(fLongModels[Channel]);
  FreeAndNil(fShortModels[Channel]);
 end;
 FreeAndNil(fBlocks[false]);
 FreeAndNil(fBlocks[true]);
 if fOwnsSetup then begin
  FreeAndNil(fSetup);
 end;
 fInput:=nil;
 fBytes:=nil;
 inherited Destroy;
end;

function TPasLLMAudioVorbisEncoder.Output:TPasLLMUInt8DynamicArray;
begin
 result:=fOgg.Output;
end;

class function TPasLLMAudioVorbisEncoder.LongBlockExponent(const aSampleRate:TPasLLMInt32):TPasLLMInt32;
begin
 result:=Min(Max(round(Log2(Max(aSampleRate,1)*0.046)),9),13);
end;

class function TPasLLMAudioVorbisEncoder.NominalBitRate(const aSampleRate,aChannels:TPasLLMInt32;const aQuality:TPasLLMDouble):TPasLLMInt32;
var Quality,Rate,Lowpass,Band,Channels:TPasLLMDouble;
begin
 if IsNan(aQuality) then begin
  Quality:=3.0;
 end else begin
  Quality:=Min(Max(aQuality,MinimumQuality),MaximumQuality);
 end;
 Rate:=QualityValue(QualityBitRate,Quality)*1000.0;

 // The share of the band a lower rate leaves
 Lowpass:=Min(QualityValue(QualityLowpass,Quality),22050.0);
 Band:=Min(aSampleRate*0.5,Lowpass)/Lowpass;
 Rate:=Rate*Power(Max(Band,0.05),0.7);

 // The channels as pairs: a single one costs some 60 % of a pair, the LFE channel little
 case aChannels of
  1:begin
   Channels:=0.6;
  end;
  2:begin
   Channels:=1.0;
  end;
  3:begin
   Channels:=1.6;
  end;
  4:begin
   Channels:=2.0;
  end;
  5:begin
   Channels:=2.6;
  end;
  6:begin
   Channels:=2.7;
  end;
  7:begin
   Channels:=3.3;
  end;
  else begin
   Channels:=3.7;
  end;
 end;
 result:=round(Rate*Channels);
end;

procedure TPasLLMAudioVorbisEncoder.SetupChannels;
var Pairs,Singles:TPasLLMAudioVorbisEncoderIntegers;
    Effects,Index,Count:TPasLLMInt32;

 procedure AddSubmap(const aKind,aFirst,aSecond:TPasLLMInt32);
 begin
  fSubmapKind[Count]:=aKind;
  if aSecond>=0 then begin
   SetLength(fSubmapChannels[Count],2);
   fSubmapChannels[Count][0]:=aFirst;
   fSubmapChannels[Count][1]:=aSecond;
   fSubmapOfChannel[aFirst]:=Count;
   fSubmapOfChannel[aSecond]:=Count;
  end else begin
   SetLength(fSubmapChannels[Count],1);
   fSubmapChannels[Count][0]:=aFirst;
   fSubmapOfChannel[aFirst]:=Count;
  end;
  inc(Count);
 end;

begin
 Pairs:=nil;
 Singles:=nil;
 Effects:=-1;

 // The layouts of the specification: which channels make pairs, which stand alone
 case fChannels of
  1:begin
   Singles:=[0];
  end;
  2:begin
   Pairs:=[0,1];
  end;
  3:begin
   Pairs:=[0,2];
   Singles:=[1];
  end;
  4:begin
   Pairs:=[0,1,2,3];
  end;
  5:begin
   Pairs:=[0,2,3,4];
   Singles:=[1];
  end;
  6:begin
   Pairs:=[0,2,3,4];
   Singles:=[1];
   Effects:=5;
  end;
  7:begin
   Pairs:=[0,2,3,4];
   Singles:=[1,5];
   Effects:=6;
  end;
  else begin
   Pairs:=[0,2,3,4,5,6];
   Singles:=[1];
   Effects:=7;
  end;
 end;

 // The pairs, the single channels and the LFE channel, a submap each
 fCouplingMagnitude:=nil;
 fCouplingAngle:=nil;
 fSubmapKind:=nil;
 fSubmapChannels:=nil;
 fSubmapOfChannel:=nil;
 SetLength(fSubmapOfChannel,fChannels);
 SetLength(fCouplingMagnitude,length(Pairs) div 2);
 SetLength(fCouplingAngle,length(Pairs) div 2);
 Count:=(length(Pairs) div 2)+length(Singles);
 if Effects>=0 then begin
  inc(Count);
 end;
 SetLength(fSubmapKind,Count);
 SetLength(fSubmapChannels,Count);
 Count:=0;
 for Index:=0 to (length(Pairs) div 2)-1 do begin
  fCouplingMagnitude[Index]:=Pairs[Index*2];
  fCouplingAngle[Index]:=Pairs[(Index*2)+1];
  AddSubmap(ResidueKindPair,Pairs[Index*2],Pairs[(Index*2)+1]);
 end;
 for Index:=0 to length(Singles)-1 do begin
  AddSubmap(ResidueKindSingle,Singles[Index],-1);
 end;
 if Effects>=0 then begin
  AddSubmap(ResidueKindEffects,Effects,-1);
 end;
 if Count>16 then begin
  raise EPasLLMAudio.Create('Vorbis: too many submaps');
 end;
end;

procedure TPasLLMAudioVorbisEncoder.PutByte(const aValue:TPasLLMUInt8);
begin
 if fByteCount>=length(fBytes) then begin
  SetLength(fBytes,(fByteCount*2)+4096);
 end;
 fBytes[fByteCount]:=aValue;
 inc(fByteCount);
end;

// aCount bits of aValue, the lowest first, into the lowest free bits of the bytes
procedure TPasLLMAudioVorbisEncoder.PutBits(const aValue:TPasLLMUInt32;const aCount:TPasLLMInt32);
begin
 if aCount<=0 then begin
  exit;
 end;
 if aCount<32 then begin
  fAccumulator:=fAccumulator or (TPasLLMUInt64(aValue and ((TPasLLMUInt32(1) shl aCount)-1)) shl fAccumulatorBits);
 end else begin
  fAccumulator:=fAccumulator or (TPasLLMUInt64(aValue) shl fAccumulatorBits);
 end;
 inc(fAccumulatorBits,aCount);
 while fAccumulatorBits>=8 do begin
  PutByte(TPasLLMUInt8(fAccumulator and $ff));
  fAccumulator:=fAccumulator shr 8;
  dec(fAccumulatorBits,8);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.PutString(const aValue:TPasLLMRawByteString);
var Index:TPasLLMInt32;
begin
 for Index:=1 to length(aValue) do begin
  PutBits(ord(aValue[Index]),8);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.PutText(const aValue:TPasLLMUTF8String);
var Index:TPasLLMInt32;
begin
 for Index:=1 to length(aValue) do begin
  PutBits(ord(aValue[Index]),8);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.AlignToByte;
begin
 if fAccumulatorBits>0 then begin
  PutBits(0,8-fAccumulatorBits);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.BeginPacket;
begin
 fByteCount:=0;
 fAccumulator:=0;
 fAccumulatorBits:=0;
end;

procedure TPasLLMAudioVorbisEncoder.EndPacket(const aGranule:TPasLLMInt64;const aFlush,aLast:boolean;const aAudio:boolean);
begin
 AlignToByte;
 fOgg.WritePacket(@fBytes[0],fByteCount,aGranule,aFlush,aLast);
 if aAudio then begin
  inc(fAudioBytes,fByteCount);
 end else begin
  inc(fHeaderBytes,fByteCount);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.WriteCodeword(const aBook,aEntry:TPasLLMInt32);
var Book:PPasLLMAudioVorbisEncoderBook;
begin
 Book:=@fSetup.fBooks[aBook];
 PutBits(Book^.Codewords[aEntry],Book^.Lengths[aEntry]);
 if assigned(fStatistics) then begin
  fStatistics.Add(aBook,aEntry);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.WriteIdentificationHeader;
begin
 BeginPacket;
 PutBits(1,8);
 PutString('vorbis');
 PutBits(0,32);
 PutBits(fChannels,8);
 PutBits(TPasLLMUInt32(fSampleRate),32);
 PutBits(0,32);
 PutBits(TPasLLMUInt32(fNominalBitRate),32);
 PutBits(0,32);
 PutBits(fShortExponent,4);
 PutBits(fLongExponent,4);
 PutBits(1,1);
 EndPacket(0,true,false,false);
end;

procedure TPasLLMAudioVorbisEncoder.WriteCommentHeader(const aComments:TPasLLMAudioTagComments);
var Index:TPasLLMInt32;
begin
 BeginPacket;
 PutBits(3,8);
 PutString('vorbis');
 PutBits(length(fVendor),32);
 PutText(fVendor);
 PutBits(length(aComments),32);
 for Index:=0 to length(aComments)-1 do begin
  PutBits((length(aComments[Index].Name)+1)+length(aComments[Index].Value),32);
  PutText(aComments[Index].Name);
  PutBits(ord('='),8);
  PutText(aComments[Index].Value);
 end;
 PutBits(1,1);
 EndPacket(0,false,false,false);
end;

procedure TPasLLMAudioVorbisEncoder.WriteBook(const aBook:TPasLLMAudioVorbisEncoderBook);
var Entry,Bits:TPasLLMInt32;
begin
 PutBits($564342,24);
 PutBits(aBook.Dimensions,16);
 PutBits(aBook.Entries,24);

 // Not ordered, not sparse: the length of each entry
 PutBits(0,1);
 PutBits(0,1);
 for Entry:=0 to aBook.Entries-1 do begin
  PutBits(aBook.Lengths[Entry]-1,5);
 end;

 // The lattice: minimum, step, the bits of the multiplicands, which are just 0 to Values-1
 PutBits(aBook.Lookup,4);
 if aBook.Lookup=1 then begin
  PutBits(Float32Pack(aBook.Minimum),32);
  PutBits(Float32Pack(aBook.Delta),32);
  Bits:=Max(1,ILog(aBook.Values-1));
  PutBits(Bits-1,4);
  PutBits(0,1);
  for Entry:=0 to aBook.Values-1 do begin
   PutBits(Entry,Bits);
  end;
 end;
end;

procedure TPasLLMAudioVorbisEncoder.WriteFloorSetup(const aBlock:TPasLLMAudioVorbisEncoderBlock);
var Index,MaximumClass,FloorClass,Subbook:TPasLLMInt32;
    ClassData:PPasLLMAudioVorbisEncoderFloorClass;
begin
 PutBits(1,16);
 PutBits(length(aBlock.fPartitionClasses),5);
 MaximumClass:=-1;
 for Index:=0 to length(aBlock.fPartitionClasses)-1 do begin
  PutBits(aBlock.fPartitionClasses[Index],4);
  MaximumClass:=Max(MaximumClass,aBlock.fPartitionClasses[Index]);
 end;
 for FloorClass:=0 to MaximumClass do begin
  ClassData:=@fSetup.fFloorClasses[FloorClass];
  PutBits(ClassData^.Dimensions-1,3);
  PutBits(ClassData^.SubclassBits,2);
  if ClassData^.SubclassBits>0 then begin
   PutBits(ClassData^.Masterbook,8);
  end;
  for Subbook:=0 to (1 shl ClassData^.SubclassBits)-1 do begin
   PutBits(ClassData^.Subbooks[Subbook]+1,8);
  end;
 end;
 PutBits(FloorMultiplier-1,2);
 PutBits(aBlock.fRangeBits,4);
 for Index:=2 to aBlock.fPosts-1 do begin
  PutBits(aBlock.fX[Index],aBlock.fRangeBits);
 end;
end;

procedure TPasLLMAudioVorbisEncoder.WriteResidueSetup(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aKind:TPasLLMInt32);
var Layout,ResidueClass,Pass,Cascade:TPasLLMInt32;
    Residue:PPasLLMAudioVorbisEncoderResidueLayout;
begin
 if aKind=ResidueKindPair then begin
  Layout:=TPasLLMAudioVorbisEncoderSetup.ResidueLayoutPair;
  PutBits(2,16);
 end else begin
  Layout:=TPasLLMAudioVorbisEncoderSetup.ResidueLayoutSingle;
  PutBits(1,16);
 end;
 Residue:=@fSetup.fResidues[Layout];
 PutBits(0,24);
 PutBits(aBlock.fResidueEnd[aKind],24);
 PutBits(Residue^.PartitionSize-1,24);
 PutBits(length(Residue^.Books)-1,6);
 PutBits(Residue^.Classbook,8);
 for ResidueClass:=0 to length(Residue^.Books)-1 do begin
  Cascade:=0;
  for Pass:=0 to 7 do begin
   if Residue^.Books[ResidueClass][Pass]>=0 then begin
    Cascade:=Cascade or (1 shl Pass);
   end;
  end;
  PutBits(Cascade and 7,3);
  if (Cascade shr 3)<>0 then begin
   PutBits(1,1);
   PutBits(Cascade shr 3,5);
  end else begin
   PutBits(0,1);
  end;
 end;
 for ResidueClass:=0 to length(Residue^.Books)-1 do begin
  for Pass:=0 to 7 do begin
   if Residue^.Books[ResidueClass][Pass]>=0 then begin
    PutBits(Residue^.Books[ResidueClass][Pass],8);
   end;
  end;
 end;
end;

procedure TPasLLMAudioVorbisEncoder.WriteMappingSetup(const aBlock:TPasLLMAudioVorbisEncoderBlock);
var Index,Bits,BlockIndex:TPasLLMInt32;
begin
 PutBits(0,16);
 if length(fSubmapKind)>1 then begin
  PutBits(1,1);
  PutBits(length(fSubmapKind)-1,4);
 end else begin
  PutBits(0,1);
 end;
 if length(fCouplingMagnitude)>0 then begin
  PutBits(1,1);
  PutBits(length(fCouplingMagnitude)-1,8);
  Bits:=ILog(fChannels-1);
  for Index:=0 to length(fCouplingMagnitude)-1 do begin
   PutBits(fCouplingMagnitude[Index],Bits);
   PutBits(fCouplingAngle[Index],Bits);
  end;
 end else begin
  PutBits(0,1);
 end;
 PutBits(0,2);
 if length(fSubmapKind)>1 then begin
  for Index:=0 to fChannels-1 do begin
   PutBits(fSubmapOfChannel[Index],4);
  end;
 end;
 if aBlock.fLong then begin
  BlockIndex:=1;
 end else begin
  BlockIndex:=0;
 end;
 for Index:=0 to length(fSubmapKind)-1 do begin
  PutBits(0,8);
  PutBits(BlockIndex,8);
  PutBits((BlockIndex*3)+fSubmapKind[Index],8);
 end;
end;

// Codebooks, the placeholder of the time domain, the floors of the short and the long blocks, the residues of both
// for a pair, a single channel and the LFE channel, the mappings and the modes of both
procedure TPasLLMAudioVorbisEncoder.WriteSetupHeader;
var Book,Kind:TPasLLMInt32;
    Long:boolean;
begin
 BeginPacket;
 PutBits(5,8);
 PutString('vorbis');
 PutBits(length(fSetup.fBooks)-1,8);
 for Book:=0 to length(fSetup.fBooks)-1 do begin
  WriteBook(fSetup.fBooks[Book]);
 end;
 PutBits(0,6);
 PutBits(0,16);
 PutBits(1,6);
 for Long:=false to true do begin
  WriteFloorSetup(fBlocks[Long]);
 end;
 PutBits(5,6);
 for Long:=false to true do begin
  for Kind:=0 to 2 do begin
   WriteResidueSetup(fBlocks[Long],Kind);
  end;
 end;
 PutBits(1,6);
 for Long:=false to true do begin
  WriteMappingSetup(fBlocks[Long]);
 end;
 PutBits(1,6);
 for Long:=false to true do begin
  PutBits(ord(Long),1);
  PutBits(0,16);
  PutBits(0,16);
  PutBits(ord(Long),8);
 end;
 PutBits(1,1);
 EndPacket(0,true,false,false);
end;

// aCount samples of a channel from aStart on, nought before the first and after the last given
procedure TPasLLMAudioVorbisEncoder.Gather(const aChannel:TPasLLMInt32;const aStart:TPasLLMInt64;const aCount:TPasLLMInt32;const aTarget:PPasLLMDouble);
var Index,First,Last:TPasLLMInt32;
    Target:PPasLLMAudioVorbisEncoderValueArray;
    Source:TPasLLMAudioVorbisEncoderValues;
begin
 Target:=PPasLLMAudioVorbisEncoderValueArray(aTarget);
 Source:=fInput[aChannel];
 First:=Max(0,Min(aCount,-aStart));
 Last:=Max(First,Min(aCount,fInputCount-aStart));
 for Index:=0 to First-1 do begin
  Target^[Index]:=0.0;
 end;
 for Index:=First to Last-1 do begin
  Target^[Index]:=Source[(aStart+Index)-fInputStart];
 end;
 for Index:=Last to aCount-1 do begin
  Target^[Index]:=0.0;
 end;
end;

// An attack within the reach of a slot: in pieces of a quarter of a short block, the energy of the first difference
// against its mean over the pieces before
function TPasLLMAudioVorbisEncoder.SlotHasAttack(const aSlot:TPasLLMInt64):boolean;
var Center,From,Upto,Start:TPasLLMInt64;
    Piece,Count,Index,Channel,Sample,Other:TPasLLMInt32;
    Previous,Value,Sum,Background:TPasLLMDouble;
begin
 result:=false;
 if aSlot<=0 then begin
  exit;
 end;
 Center:=aSlot*(fLongSize shr 1);
 From:=(Center-(fLongSize shr 2))-(fShortSize shr 1);
 Upto:=(Center+(fLongSize shr 2))+(fShortSize shr 1);
 Piece:=Max(16,fShortSize shr 2);
 Start:=(From div Piece)-AttackHistory;
 Count:=TPasLLMInt32((((Upto+Piece)-1) div Piece)-Start);
 if length(fAttackEnergy)<Count then begin
  SetLength(fAttackEnergy,Count);
 end;
 if length(fGather)<((Count*Piece)+1) then begin
  SetLength(fGather,(Count*Piece)+1);
 end;
 for Channel:=0 to fChannels-1 do begin
  Gather(Channel,(Start*Piece)-1,(Count*Piece)+1,@fGather[0]);
  Previous:=fGather[0];
  for Index:=0 to Count-1 do begin
   Sum:=0.0;
   for Sample:=1 to Piece do begin
    Value:=fGather[(Index*Piece)+Sample];
    Sum:=Sum+sqr(Value-Previous);
    Previous:=Value;
   end;
   fAttackEnergy[Index]:=Sum/Piece;
  end;
  for Index:=AttackHistory to Count-1 do begin
   if fAttackEnergy[Index]>AttackFloor then begin
    Background:=0.0;
    for Other:=Index-AttackHistory to Index-1 do begin
     Background:=Background+fAttackEnergy[Other];
    end;
    Background:=Background/AttackHistory;
    if fAttackEnergy[Index]>(fAttackRatio*Background) then begin
     result:=true;
     exit;
    end;
   end;
  end;
 end;
end;

// The window of the specification over a block: the slopes of its own size, or towards a short block one of the
// short size in the middle of its half, nought outside of it and one inside
procedure TPasLLMAudioVorbisEncoder.ApplyWindow(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aPreviousLong,aNextLong:boolean;const aSource,aTarget:PPasLLMDouble);
var Index,Size,Half,ShortHalf,Start:TPasLLMInt32;
    Source,Target:PPasLLMAudioVorbisEncoderValueArray;
    ShortSlope:TPasLLMAudioVorbisEncoderValues;
begin
 Source:=PPasLLMAudioVorbisEncoderValueArray(aSource);
 Target:=PPasLLMAudioVorbisEncoderValueArray(aTarget);
 Size:=aBlock.fSize;
 Half:=aBlock.fHalf;
 ShortSlope:=fBlocks[false].fSlope;
 ShortHalf:=fBlocks[false].fHalf;

 // The left half
 if (not aBlock.fLong) or aPreviousLong then begin
  for Index:=0 to Half-1 do begin
   Target^[Index]:=Source^[Index]*aBlock.fSlope[Index];
  end;
 end else begin
  Start:=(Size shr 2)-(ShortHalf shr 1);
  for Index:=0 to Start-1 do begin
   Target^[Index]:=0.0;
  end;
  for Index:=0 to ShortHalf-1 do begin
   Target^[Start+Index]:=Source^[Start+Index]*ShortSlope[Index];
  end;
  for Index:=Start+ShortHalf to Half-1 do begin
   Target^[Index]:=Source^[Index];
  end;
 end;

 // The right half
 if (not aBlock.fLong) or aNextLong then begin
  for Index:=0 to Half-1 do begin
   Target^[Half+Index]:=Source^[Half+Index]*aBlock.fSlope[(Half-1)-Index];
  end;
 end else begin
  Start:=((Size*3) shr 2)-(ShortHalf shr 1);
  for Index:=Half to Start-1 do begin
   Target^[Index]:=Source^[Index];
  end;
  for Index:=0 to ShortHalf-1 do begin
   Target^[Start+Index]:=Source^[Start+Index]*ShortSlope[(ShortHalf-1)-Index];
  end;
  for Index:=Start+ShortHalf to Size-1 do begin
   Target^[Index]:=0.0;
  end;
 end;
end;

// The model of the long blocks at the centre of a slot: it follows every slot, short ones too, so that it always
// sees the two blocks before half a long block apart, as its prediction wants them
procedure TPasLLMAudioVorbisEncoder.AnalyzeLongModel(const aChannel:TPasLLMInt32;const aCenter:TPasLLMInt64);
begin
 Gather(aChannel,aCenter-(fLongSize shr 1),fLongSize,@fModelGather[0]);
 fLongModels[aChannel].Analyze(@fModelGather[0]);
end;

// The model of the short blocks at the centre of one: it follows them on their grid of half a short block, on which
// all of them lie; where a run of them begins, it starts from nought two steps before the first, so that its
// prediction has the two blocks before and its limit against pre-echoes knows the quiet before an attack
procedure TPasLLMAudioVorbisEncoder.AnalyzeShortModel(const aChannel:TPasLLMInt32;const aCenter:TPasLLMInt64);
var Step,Position:TPasLLMInt64;
begin
 Step:=fShortSize shr 1;
 if fShortModelCenters[aChannel]=(aCenter-Step) then begin
  Position:=aCenter;
 end else begin
  fShortModels[aChannel].Reset;
  Position:=aCenter-(2*Step);
 end;
 while Position<=aCenter do begin
  Gather(aChannel,Position-(fShortSize shr 1),fShortSize,@fModelGather[0]);
  fShortModels[aChannel].Analyze(@fModelGather[0]);
  inc(Position,Step);
 end;
 fShortModelCenters[aChannel]:=aCenter;
end;

// A value of the residue rounded to the nearest integer, nought within the dead zone
function TPasLLMAudioVorbisEncoder.QuantizeValue(const aValue:TPasLLMDouble):TPasLLMInt32;
var Magnitude:TPasLLMDouble;
begin
 Magnitude:=abs(aValue);
 if Magnitude<fDeadzone then begin
  result:=0;
 end else begin
  if Magnitude>fMaximumValue then begin
   result:=fMaximumValue;
  end else begin
   result:=Max(1,trunc(Magnitude+0.5));
  end;
  if aValue<0.0 then begin
   result:=-result;
  end;
 end;
end;

// One channel of a block: the floor from the threshold of the model, coded as the decoder will read it and drawn as
// it will draw it, and the residue rounded over it
procedure TPasLLMAudioVorbisEncoder.AnalyzeChannel(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aChannel:TPasLLMInt32;const aModel:TPasLLMAudioPsychoacoustics);
var Line,Half,Post,Index,LowNeighbor,HighNeighbor,Predicted,Target,Value,HighRoom,LowRoom,Room,Difference,LastX,LastY,
    PostX,PostY,Partition:TPasLLMInt32;
    Scale,Allowed,Sum,Smallest,Mean,InverseStep,Tonality,Factor,Peak,Lowest:TPasLLMDouble;
    Coefficients,Floor:TPasLLMAudioVorbisEncoderValues;
    Quantized,Values:TPasLLMAudioVorbisEncoderIntegers;
    Used:boolean;
begin
 Half:=aBlock.fHalf;
 Coefficients:=fCoefficients[aChannel];
 Floor:=fFloorCurve[aChannel];
 Quantized:=fQuantized[aChannel];
 Values:=fFloorValues[aChannel];

 // The floor wanted at each line, in its steps: the square root of twelve times the noise allowed, the power of a
 // rounding error of a step. A line of the MDCT lies between two of the model and takes the mean of their thresholds
 Scale:=aBlock.fThresholdScale*fNoiseFactor;
 InverseStep:=255.0/ln(FloorInverseDecibels[255]/FloorInverseDecibels[0]);
 Partition:=-1;
 Factor:=1.0;
 for Line:=0 to Half-1 do begin
  if aModel.PartitionOfLine[Line]<>Partition then begin
   Partition:=aModel.PartitionOfLine[Line];
   Tonality:=aModel.PartitionTonality[Partition];
   Factor:=Scale*Power(10.0,((Tonality*TonalRelief)-((1.0-Tonality)*NoiseTightening))/10.0);
  end;
  Allowed:=Max((((aModel.Threshold[Line]+aModel.Threshold[Line+1])*0.5)*Factor)*aBlock.fEmphasis[Line],1e-30);
  fFloorTarget[Line]:=Min(Max((255.0+((0.5*ln(Allowed))*InverseStep))/FloorMultiplier,0.0),FloorRange-1);
 end;

 // No lower than LowestFloor below the loudest line of the block. Where a sound sets in after silence the model's
 // limit against pre-echoes holds the threshold near the one in quiet, and a floor that far below the signal would
 // ask for values beyond the reach of the books; noise 72 dB below the loudest line goes unheard anyway, and in quiet
 // material at the highest qualities the bound saves a quarter of the bits
 Peak:=0.0;
 for Line:=0 to aBlock.fCutoffLine-1 do begin
  Peak:=Max(Peak,abs(Coefficients[Line]));
 end;
 if Peak>0.0 then begin
  Lowest:=Min((255.0+(ln(Peak/LowestFloor)*InverseStep))/FloorMultiplier,FloorRange-1);
  for Line:=0 to Half-1 do begin
   fFloorTarget[Line]:=Max(fFloorTarget[Line],Lowest);
  end;
 end;

 // Each post: the mean over its part of the spectrum, at most two steps above the lowest value there
 for Post:=0 to aBlock.fPosts-1 do begin
  if Post=1 then begin
   continue;
  end;
  Sum:=0.0;
  Smallest:=FloorRange;
  for Line:=aBlock.fRegionStart[Post] to aBlock.fRegionEnd[Post]-1 do begin
   Sum:=Sum+fFloorTarget[Line];
   Smallest:=Min(Smallest,fFloorTarget[Line]);
  end;
  Mean:=Sum/Max(1,aBlock.fRegionEnd[Post]-aBlock.fRegionStart[Post]);
  fPostTarget[Post]:=Min(Max(trunc(Min(Mean,Smallest+FloorSlack)+0.5),0),FloorRange-1);
 end;

 // The two ends, which predict the first posts: the lower one no higher than the first post above it (the threshold
 // in quiet rises steeply towards nought), the upper one the last post of the band
 fPostTarget[0]:=Min(fPostTarget[0],fPostTarget[aBlock.fSorted[1]]);
 fPostTarget[1]:=fPostTarget[aBlock.fSorted[aBlock.fPosts-2]];

 // The values of the stream: the two ends as they are, each post after them against its prediction, left as
 // predicted where that lies within the tolerance
 Values[0]:=fPostTarget[0];
 Values[1]:=fPostTarget[1];
 fFinalY[0]:=fPostTarget[0];
 fFinalY[1]:=fPostTarget[1];
 fStep2[0]:=true;
 fStep2[1]:=true;
 for Post:=2 to aBlock.fPosts-1 do begin
  LowNeighbor:=aBlock.fLow[Post];
  HighNeighbor:=aBlock.fHigh[Post];
  Predicted:=RenderPoint(aBlock.fX[LowNeighbor],fFinalY[LowNeighbor],aBlock.fX[HighNeighbor],fFinalY[HighNeighbor],aBlock.fX[Post]);
  Target:=fPostTarget[Post];
  if abs(Target-Predicted)<=FloorTolerance then begin
   Values[Post]:=0;
   fFinalY[Post]:=Predicted;
   fStep2[Post]:=false;
  end else begin
   HighRoom:=FloorRange-Predicted;
   LowRoom:=Predicted;
   if HighRoom<LowRoom then begin
    Room:=HighRoom*2;
   end else begin
    Room:=LowRoom*2;
   end;
   Difference:=Target-Predicted;
   if (Difference>0) and ((Difference*2)<Room) then begin
    Value:=Difference*2;
   end else if (Difference<0) and ((((-Difference)*2)-1)<Room) then begin
    Value:=((-Difference)*2)-1;
   end else if HighRoom>LowRoom then begin
    Value:=Target;
   end else begin
    Value:=(FloorRange-1)-Target;
   end;
   Values[Post]:=Value;
   fFinalY[Post]:=Target;
   fStep2[Post]:=true;
   fStep2[LowNeighbor]:=true;
   fStep2[HighNeighbor]:=true;
  end;
 end;

 // The curve through the posts that count, as the decoder draws it
 LastX:=0;
 LastY:=fFinalY[aBlock.fSorted[0]]*FloorMultiplier;
 for Index:=1 to aBlock.fPosts-1 do begin
  Post:=aBlock.fSorted[Index];
  if fStep2[Post] then begin
   PostX:=aBlock.fX[Post];
   PostY:=fFinalY[Post]*FloorMultiplier;
   RenderLine(LastX,LastY,PostX,PostY,PPasLLMAudioVorbisEncoderIntegerArray(@fFloorIndex[0]),Half);
   LastX:=PostX;
   LastY:=PostY;
  end;
 end;
 for Line:=0 to Half-1 do begin
  Floor[Line]:=FloorInverseDecibels[Min(Max(fFloorIndex[Line],0),255)];
 end;

 // The residue over the floor, up to the end of the band
 Used:=false;
 for Line:=0 to aBlock.fCutoffLine-1 do begin
  Quantized[Line]:=QuantizeValue(Coefficients[Line]/Floor[Line]);
  if Quantized[Line]<>0 then begin
   Used:=true;
  end;
 end;
 for Line:=aBlock.fCutoffLine to Half-1 do begin
  Quantized[Line]:=0;
 end;
 fUsed[aChannel]:=Used;
end;

// Square polar coupling of each pair: losslessly on the rounded values below the stereo point, above it one
// magnitude for both that keeps their energy, with an angle of nought; a pair with one channel unused gives the other
// one's values to both
procedure TPasLLMAudioVorbisEncoder.CoupleChannels(const aBlock:TPasLLMAudioVorbisEncoderBlock);
var Pair,MagnitudeChannel,AngleChannel,Line,MagnitudeValue,AngleValue,Sign:TPasLLMInt32;
    QuantizedM,QuantizedA:TPasLLMAudioVorbisEncoderIntegers;
    CoefficientsM,CoefficientsA,FloorM,FloorA:TPasLLMAudioVorbisEncoderValues;
    Value:TPasLLMDouble;
begin
 for Pair:=0 to length(fCouplingMagnitude)-1 do begin
  MagnitudeChannel:=fCouplingMagnitude[Pair];
  AngleChannel:=fCouplingAngle[Pair];
  QuantizedM:=fQuantized[MagnitudeChannel];
  QuantizedA:=fQuantized[AngleChannel];
  if fUsed[MagnitudeChannel] and fUsed[AngleChannel] then begin
   CoefficientsM:=fCoefficients[MagnitudeChannel];
   CoefficientsA:=fCoefficients[AngleChannel];
   FloorM:=fFloorCurve[MagnitudeChannel];
   FloorA:=fFloorCurve[AngleChannel];
   for Line:=0 to aBlock.fCutoffLine-1 do begin
    if Line<aBlock.fStereoLine then begin
     MagnitudeValue:=QuantizedM[Line];
     AngleValue:=QuantizedA[Line];
     if abs(MagnitudeValue)>abs(AngleValue) then begin
      if MagnitudeValue>0 then begin
       QuantizedA[Line]:=MagnitudeValue-AngleValue;
      end else begin
       QuantizedA[Line]:=AngleValue-MagnitudeValue;
      end;
      QuantizedM[Line]:=MagnitudeValue;
     end else begin
      if AngleValue>0 then begin
       QuantizedA[Line]:=MagnitudeValue-AngleValue;
      end else begin
       QuantizedA[Line]:=AngleValue-MagnitudeValue;
      end;
      QuantizedM[Line]:=AngleValue;
     end;
    end else begin
     Value:=sqrt((sqr(CoefficientsM[Line])+sqr(CoefficientsA[Line]))/(sqr(FloorM[Line])+sqr(FloorA[Line])));
     if ((CoefficientsM[Line]/FloorM[Line])+(CoefficientsA[Line]/FloorA[Line]))<0.0 then begin
      Sign:=-1;
     end else begin
      Sign:=1;
     end;
     QuantizedM[Line]:=Sign*QuantizeValue(Value);
     QuantizedA[Line]:=0;
    end;
   end;
  end else if fUsed[AngleChannel] then begin
   for Line:=0 to aBlock.fCutoffLine-1 do begin
    QuantizedM[Line]:=QuantizedA[Line];
    QuantizedA[Line]:=0;
   end;
  end else if fUsed[MagnitudeChannel] then begin
   for Line:=0 to aBlock.fCutoffLine-1 do begin
    QuantizedA[Line]:=0;
   end;
  end;
 end;
end;

// The floor of a channel: unused, or the two ends and the partitions of posts, each with the subclass books that
// cost the fewest bits
procedure TPasLLMAudioVorbisEncoder.WriteFloor(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aChannel:TPasLLMInt32);
var Partition,FloorClass,Offset,Post,Dimensions,Bits,Mask,Subbook,Book,Combination,Combinations,Rest,
    Cost,BestCost,Best:TPasLLMInt32;
    Values:TPasLLMAudioVorbisEncoderIntegers;
    Costs:TPasLLMAudioVorbisSubbookCosts;
    Possible:boolean;
    ClassData:PPasLLMAudioVorbisEncoderFloorClass;
    BookData:PPasLLMAudioVorbisEncoderBook;
begin
 if not fUsed[aChannel] then begin
  PutBits(0,1);
  exit;
 end;
 PutBits(1,1);
 FillChar(Costs,SizeOf(Costs),#0);
 Values:=fFloorValues[aChannel];
 PutBits(Values[0],FloorValueBits);
 PutBits(Values[1],FloorValueBits);
 Offset:=2;
 for Partition:=0 to length(aBlock.fPartitionClasses)-1 do begin
  FloorClass:=aBlock.fPartitionClasses[Partition];
  ClassData:=@fSetup.fFloorClasses[FloorClass];
  Dimensions:=ClassData^.Dimensions;
  Bits:=ClassData^.SubclassBits;
  Mask:=(1 shl Bits)-1;

  // What each subclass book costs for each post, -1 where it cannot code it
  for Post:=0 to Dimensions-1 do begin
   for Subbook:=0 to Mask do begin
    Book:=ClassData^.Subbooks[Subbook];
    if Book<0 then begin
     if Values[Offset+Post]=0 then begin
      Costs[Post,Subbook]:=0;
     end else begin
      Costs[Post,Subbook]:=-1;
     end;
    end else begin
     BookData:=@fSetup.fBooks[Book];
     if Values[Offset+Post]<BookData^.Entries then begin
      Costs[Post,Subbook]:=BookData^.Lengths[Values[Offset+Post]];
     end else begin
      Costs[Post,Subbook]:=-1;
     end;
    end;
   end;
  end;

  // The cheapest choice of the books with the codeword of the master book naming it
  Best:=0;
  if Bits>0 then begin
   Combinations:=1 shl (Bits*Dimensions);
   BestCost:=MaxInt;
   for Combination:=0 to Combinations-1 do begin
    Cost:=fSetup.fBooks[ClassData^.Masterbook].Lengths[Combination];
    Rest:=Combination;
    Possible:=true;
    for Post:=0 to Dimensions-1 do begin
     if Costs[Post,Rest and Mask]<0 then begin
      Possible:=false;
      break;
     end;
     inc(Cost,Costs[Post,Rest and Mask]);
     Rest:=Rest shr Bits;
    end;
    if Possible and (Cost<BestCost) then begin
     BestCost:=Cost;
     Best:=Combination;
    end;
   end;
   WriteCodeword(ClassData^.Masterbook,Best);
  end;
  Rest:=Best;
  for Post:=0 to Dimensions-1 do begin
   Book:=ClassData^.Subbooks[Rest and Mask];
   Rest:=Rest shr Bits;
   if Book>=0 then begin
    WriteCodeword(Book,Min(Values[Offset+Post],fSetup.fBooks[Book].Entries-1));
   end;
  end;
  inc(Offset,Dimensions);

 end;
end;

// The bits a partition costs in a class: pass after pass the nearest value of its book taken from what is left, the
// books' codewords summed; infinite where something is left at the end
function TPasLLMAudioVorbisEncoder.PartitionCost(const aLayout:TPasLLMAudioVorbisEncoderResidueLayout;const aClass:TPasLLMInt32;const aValues:PPasLLMAudioVorbisEncoderIntegerArray;const aCount:TPasLLMInt32):TPasLLMDouble;
var Pass,Book,Index,Dimension,Entry,Multiplier,Step,Value,Rest,Position:TPasLLMInt32;
    Cost:TPasLLMInt64;
    BookData:PPasLLMAudioVorbisEncoderBook;
begin
 for Index:=0 to aCount-1 do begin
  fResidual[Index]:=aValues^[Index];
 end;
 Cost:=0;
 for Pass:=0 to aLayout.LastPass do begin
  Book:=aLayout.Books[aClass][Pass];
  if Book<0 then begin
   continue;
  end;
  BookData:=@fSetup.fBooks[Book];
  Step:=BookData^.Delta;
  Position:=0;
  while Position<aCount do begin
   Entry:=0;
   Multiplier:=1;
   for Dimension:=0 to BookData^.Dimensions-1 do begin
    Rest:=fResidual[Position+Dimension]-BookData^.Minimum;
    if Rest<=0 then begin
     Value:=0;
    end else begin
     Value:=Min((Rest+(Step shr 1)) div Step,BookData^.Values-1);
    end;
    dec(fResidual[Position+Dimension],BookData^.Minimum+(Step*Value));
    inc(Entry,Value*Multiplier);
    Multiplier:=Multiplier*BookData^.Values;
   end;
   inc(Cost,BookData^.Lengths[Entry]);
   inc(Position,BookData^.Dimensions);
  end;
 end;
 for Index:=0 to aCount-1 do begin
  if fResidual[Index]<>0 then begin
   result:=Infinity;
   exit;
  end;
 end;
 result:=Cost;
end;

function TPasLLMAudioVorbisEncoder.ChooseClass(const aLayout:TPasLLMAudioVorbisEncoderResidueLayout;const aValues:PPasLLMAudioVorbisEncoderIntegerArray;const aCount:TPasLLMInt32):TPasLLMInt32;
var Index,Largest,ResidueClass,Widest:TPasLLMInt32;
    Cost,BestCost:TPasLLMDouble;
begin
 Largest:=0;
 for Index:=0 to aCount-1 do begin
  Largest:=Max(Largest,abs(aValues^[Index]));
 end;
 result:=-1;
 BestCost:=Infinity;
 Widest:=0;
 for ResidueClass:=0 to length(aLayout.Books)-1 do begin
  if aLayout.Reach[ResidueClass]>aLayout.Reach[Widest] then begin
   Widest:=ResidueClass;
  end;
  if aLayout.Reach[ResidueClass]>=Largest then begin
   Cost:=aLayout.ClassCost[ResidueClass]+PartitionCost(aLayout,ResidueClass,aValues,aCount);
   if Cost<BestCost then begin
    BestCost:=Cost;
    result:=ResidueClass;
   end;
  end;
 end;

 // Beyond every class: held within the widest one
 if result<0 then begin
  for Index:=0 to aCount-1 do begin
   aValues^[Index]:=Min(Max(aValues^[Index],-aLayout.Reach[Widest]),aLayout.Reach[Widest]);
  end;
  result:=Widest;
 end;
end;

procedure TPasLLMAudioVorbisEncoder.WritePartitionPass(const aLayout:TPasLLMAudioVorbisEncoderResidueLayout;const aClass,aPass:TPasLLMInt32;const aValues:PPasLLMAudioVorbisEncoderIntegerArray;const aCount:TPasLLMInt32);
var Pass,Book,Index,Dimension,Entry,Multiplier,Step,Value,Rest,Position:TPasLLMInt32;
    BookData:PPasLLMAudioVorbisEncoderBook;
begin
 for Index:=0 to aCount-1 do begin
  fResidual[Index]:=aValues^[Index];
 end;
 for Pass:=0 to aPass do begin
  Book:=aLayout.Books[aClass][Pass];
  if Book<0 then begin
   continue;
  end;
  BookData:=@fSetup.fBooks[Book];
  Step:=BookData^.Delta;
  Position:=0;
  while Position<aCount do begin
   Entry:=0;
   Multiplier:=1;
   for Dimension:=0 to BookData^.Dimensions-1 do begin
    Rest:=fResidual[Position+Dimension]-BookData^.Minimum;
    if Rest<=0 then begin
     Value:=0;
    end else begin
     Value:=Min((Rest+(Step shr 1)) div Step,BookData^.Values-1);
    end;
    dec(fResidual[Position+Dimension],BookData^.Minimum+(Step*Value));
    inc(Entry,Value*Multiplier);
    Multiplier:=Multiplier*BookData^.Values;
   end;
   if Pass=aPass then begin
    WriteCodeword(Book,Entry);
   end;
   inc(Position,BookData^.Dimensions);
  end;
 end;
end;

// The residue of a submap: nothing where all its channels are unused, else its vector (interleaved for a pair) in
// classified partitions, pass after pass, the classwords in the first one
procedure TPasLLMAudioVorbisEncoder.WriteResidue(const aBlock:TPasLLMAudioVorbisEncoderBlock;const aSubmap:TPasLLMInt32);
var Kind,Layout,Count,Line,Lines,Partition,Partitions,Size,Pass,Index,ClassBook,Dimensions,Classes,ClassWord,
    ResidueClass,First,Second:TPasLLMInt32;
    Any:boolean;
    Residue:PPasLLMAudioVorbisEncoderResidueLayout;
begin
 Kind:=fSubmapKind[aSubmap];
 Any:=false;
 for Index:=0 to length(fSubmapChannels[aSubmap])-1 do begin
  if fUsed[fSubmapChannels[aSubmap][Index]] then begin
   Any:=true;
  end;
 end;
 if not Any then begin
  exit;
 end;
 Count:=aBlock.fResidueEnd[Kind];
 if Count<=0 then begin
  exit;
 end;

 // The vector
 if Kind=ResidueKindPair then begin
  Layout:=TPasLLMAudioVorbisEncoderSetup.ResidueLayoutPair;
  First:=fSubmapChannels[aSubmap][0];
  Second:=fSubmapChannels[aSubmap][1];
  Lines:=Count shr 1;
  for Line:=0 to Lines-1 do begin
   fVector[Line*2]:=fQuantized[First][Line];
   fVector[(Line*2)+1]:=fQuantized[Second][Line];
  end;
 end else begin
  Layout:=TPasLLMAudioVorbisEncoderSetup.ResidueLayoutSingle;
  First:=fSubmapChannels[aSubmap][0];
  for Line:=0 to Count-1 do begin
   fVector[Line]:=fQuantized[First][Line];
  end;
 end;

 // The class of each partition
 Residue:=@fSetup.fResidues[Layout];
 Size:=Residue^.PartitionSize;
 Partitions:=Count div Size;
 for Partition:=0 to Partitions-1 do begin
  fClasses[Partition]:=ChooseClass(Residue^,PPasLLMAudioVorbisEncoderIntegerArray(@fVector[Partition*Size]),Size);
 end;

 // Pass after pass; in the first one each group of partitions after the classword naming their classes
 ClassBook:=Residue^.Classbook;
 Dimensions:=fSetup.fBooks[ClassBook].Dimensions;
 Classes:=length(Residue^.Books);
 for Pass:=0 to Residue^.LastPass do begin
  Partition:=0;
  while Partition<Partitions do begin
   if Pass=0 then begin
    ClassWord:=0;
    for Index:=0 to Dimensions-1 do begin
     if (Partition+Index)<Partitions then begin
      ResidueClass:=fClasses[Partition+Index];
     end else begin
      ResidueClass:=0;
     end;
     ClassWord:=(ClassWord*Classes)+ResidueClass;
    end;
    WriteCodeword(ClassBook,ClassWord);
   end;
   for Index:=0 to Dimensions-1 do begin
    if Partition>=Partitions then begin
     break;
    end;
    if Residue^.Books[fClasses[Partition]][Pass]>=0 then begin
     WritePartitionPass(Residue^,fClasses[Partition],Pass,PPasLLMAudioVorbisEncoderIntegerArray(@fVector[Partition*Size]),Size);
    end;
    inc(Partition);
   end;
  end;
 end;
end;

procedure TPasLLMAudioVorbisEncoder.EncodeBlock(const aLong:boolean;const aCenter:TPasLLMInt64;const aPreviousLong,aNextLong,aLast:boolean);
var Block:TPasLLMAudioVorbisEncoderBlock;
    Channel,Submap:TPasLLMInt32;
    Model:TPasLLMAudioPsychoacoustics;
    Granule,Bits:TPasLLMInt64;
begin
 Block:=fBlocks[aLong];

 // The spectrum, the floor and the residue of each channel
 for Channel:=0 to fChannels-1 do begin
  Gather(Channel,aCenter-(Block.fSize shr 1),Block.fSize,@fGather[0]);
  if aLong then begin
   Model:=fLongModels[Channel];
  end else begin
   AnalyzeShortModel(Channel,aCenter);
   Model:=fShortModels[Channel];
  end;
  ApplyWindow(Block,aPreviousLong,aNextLong,@fGather[0],@fWindowed[0]);
  Block.fMDCT.Transform(@fWindowed[0],@fCoefficients[Channel][0]);
  AnalyzeChannel(Block,Channel,Model);
 end;
 CoupleChannels(Block);

 // The packet: audio, its mode, the shapes of a long window, the floors, the residues
 BeginPacket;
 PutBits(0,1);
 PutBits(ord(aLong),1);
 if aLong then begin
  PutBits(ord(aPreviousLong),1);
  PutBits(ord(aNextLong),1);
 end;
 Bits:=(TPasLLMInt64(fByteCount)*8)+fAccumulatorBits;
 for Channel:=0 to fChannels-1 do begin
  WriteFloor(Block,Channel);
 end;
 inc(fFloorBits,((TPasLLMInt64(fByteCount)*8)+fAccumulatorBits)-Bits);
 Bits:=(TPasLLMInt64(fByteCount)*8)+fAccumulatorBits;
 for Submap:=0 to length(fSubmapKind)-1 do begin
  WriteResidue(Block,Submap);
 end;
 inc(fResidueBits,((TPasLLMInt64(fByteCount)*8)+fAccumulatorBits)-Bits);
 if aLast then begin
  Granule:=fTotal;
 end else begin
  Granule:=aCenter;
 end;
 EndPacket(Granule,(fPackets=0) or (fPackets=3),aLast,true);
 inc(fPackets);
end;

// The slots whose samples are there, each one long block or as many short ones as make one
procedure TPasLLMAudioVorbisEncoder.ProcessSlots;
var Center,Need,BlockCenter:TPasLLMInt64;
    NextShort,Last:boolean;
    Index,Count,Channel:TPasLLMInt32;
begin
 while not fDone do begin
  Center:=fSlot*(fLongSize shr 1);
  Need:=((Center+(fLongSize shr 1))+(fLongSize shr 2))+fShortSize;

  // The first slots wait until there are more than four of them, so that Finish can still lay out a stream of three
  // slots or fewer
  if fSlot=0 then begin
   Need:=Max(Need,(fLongSize*2)+1);
  end;
  if (not fFinal) and (fInputCount<Need) then begin
   break;
  end;
  if fFixedLayout then begin
   NextShort:=(fSlot+1)=fForcedShortSlot;
  end else begin
   NextShort:=SlotHasAttack(fSlot+1);
  end;
  for Channel:=0 to fChannels-1 do begin
   AnalyzeLongModel(Channel,Center);
  end;
  if fSlotShort then begin
   inc(fShortSlots);
   Count:=fLongSize div fShortSize;
   for Index:=0 to Count-1 do begin
    BlockCenter:=((Center-(fLongSize shr 2))+(fShortSize shr 2))+(Index*(fShortSize shr 1));
    Last:=fFinal and (BlockCenter>=fTotal);
    EncodeBlock(false,BlockCenter,fPreviousLong,false,Last);
    fPreviousLong:=false;
    if Last then begin
     fDone:=true;
     break;
    end;
   end;
  end else begin
   Last:=fFinal and (Center>=fTotal);
   EncodeBlock(true,Center,fPreviousLong,not NextShort,Last);
   fPreviousLong:=true;
   if Last then begin
    fDone:=true;
   end;
  end;
  fSlotShort:=NextShort;
  inc(fSlot);
  DiscardInput;
 end;
end;

// The samples no slot needs any more given up
procedure TPasLLMAudioVorbisEncoder.DiscardInput;
var Keep:TPasLLMInt64;
    Channel,Count:TPasLLMInt32;
begin
 Keep:=(fSlot*(fLongSize shr 1))-(fLongSize*2);
 if (Keep-fInputStart)>=(fLongSize*4) then begin
  Count:=TPasLLMInt32(fInputCount-Keep);
  for Channel:=0 to fChannels-1 do begin
   if Count>0 then begin
    Move(fInput[Channel][Keep-fInputStart],fInput[Channel][0],Count*SizeOf(TPasLLMDouble));
   end;
  end;
  fInputStart:=Keep;
 end;
end;

procedure TPasLLMAudioVorbisEncoder.Write(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
var Frame,Channel,Position,Done,Chunk:TPasLLMInt32;
    Source:PPasLLMAudioVorbisEncoderValueArray;
    Value:TPasLLMDouble;
begin
 if fFinished or (aFrames<=0) then begin
  exit;
 end;
 Source:=PPasLLMAudioVorbisEncoderValueArray(aSamples);
 Done:=0;
 while Done<aFrames do begin

  // In pieces, so that the slots are worked off while the room stays small
  Chunk:=Min(aFrames-Done,fLongSize*4);
  Position:=TPasLLMInt32(fInputCount-fInputStart);
  if length(fInput[0])<(Position+Chunk) then begin
   for Channel:=0 to fChannels-1 do begin
    SetLength(fInput[Channel],((Position+Chunk)*2)+fLongSize);
   end;
  end;
  for Frame:=0 to Chunk-1 do begin
   for Channel:=0 to fChannels-1 do begin
    Value:=Source^[((Done+Frame)*fChannels)+Channel];
    if not (abs(Value)<=1e6) then begin
     Value:=0.0;
    end;
    fInput[Channel][Position+Frame]:=Value;
   end;
  end;
  inc(fInputCount,Chunk);
  inc(Done,Chunk);
  ProcessSlots;

 end;
end;

procedure TPasLLMAudioVorbisEncoder.Finish;
begin
 if fFinished then begin
  exit;
 end;
 fFinal:=true;
 fTotal:=fInputCount;

 // A stream of up to three slots, nothing of it written yet: long blocks, but where the fourth packet would be the
 // last one, the second slot short. Decoders that take the packet number -1 (which a count from the first packet of
 // audio as -3 gives the third packet) for none lose their count of the samples at the fourth packet, and with it
 // the end, where no granule position follows before the last page; the page flushed after the fourth packet gives
 // them the count back otherwise
 if (fSlot=0) and (fTotal<=(3*(fLongSize shr 1))) then begin
  fFixedLayout:=true;
  if fTotal>(2*(fLongSize shr 1)) then begin
   fForcedShortSlot:=1;
  end;
 end;
 ProcessSlots;
 fFinished:=true;
end;

function PasLLMEncodeVorbis(const aAudio:TPasLLMAudioSamples;const aQuality:TPasLLMDouble;const aTags:TPasLLMAudioTags;
                            out aData:TPasLLMUInt8DynamicArray;const aVendor:TPasLLMUTF8String):boolean;
const ChunkFrames=4096;
var Encoder:TPasLLMAudioVorbisEncoder;
    Buffer:TPasLLMAudioVorbisEncoderValues;
    Frame,Count,Channel,Channels:TPasLLMInt32;
    Position:TPasLLMSizeInt;
begin
 result:=false;
 aData:=nil;
 try
  aAudio.Validate;
  if (aAudio.Channels<1) or (aAudio.Channels>8) then begin
   exit;
  end;
  Channels:=aAudio.Channels;
  Encoder:=TPasLLMAudioVorbisEncoder.Create(aAudio.SampleRate,Channels,aQuality,aTags,aVendor);
  try

   // The channels interleaved, a piece after the other
   Buffer:=nil;
   SetLength(Buffer,ChunkFrames*Channels);
   Position:=0;
   while Position<aAudio.Frames do begin
    if (aAudio.Frames-Position)<ChunkFrames then begin
     Count:=TPasLLMInt32(aAudio.Frames-Position);
    end else begin
     Count:=ChunkFrames;
    end;
    for Channel:=0 to Channels-1 do begin
     for Frame:=0 to Count-1 do begin
      Buffer[(Frame*Channels)+Channel]:=aAudio.Samples[((Channel*aAudio.Frames)+Position)+Frame];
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
  result:=false;
  aData:=nil;
 end;
end;

end.
