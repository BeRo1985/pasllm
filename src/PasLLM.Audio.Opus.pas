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
unit PasLLM.Audio.Opus;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// Ogg Opus (RFC 7845) at 48 kHz, decoded and encoded.
//
// The decoder: the packets of Opus (RFC 6716, section 3), the decoder of an elementary stream of one or two channels
// in all three modes (section 4: SILK, CELT and hybrid, with the redundant frames and transitions between the modes
// of section 4.5), several streams of a multichannel packet (RFC 7845, section 5.1.1: channel mapping families 0, 1
// and 255), and the stream as a whole with pre-skip, output gain and the trimming at its end.
//
// A packet begins with its table of contents: the configuration (mode, bandwidth, frame size), whether it is stereo,
// and how many frames follow (one, two of equal size, two of different sizes, or up to 48 with their sizes or of equal
// size, with padding). In a multistream packet all streams but the last are framed self-delimiting (RFC 6716,
// appendix B), each carrying the size of its last frame.
//
// A frame of the SILK mode is decoded by SILK alone at its internal rate (8, 12 or 16 kHz) and resampled; a frame of
// the CELT mode by CELT alone; a hybrid frame codes the band up to 8 kHz by SILK at 16 kHz and the bands above (from
// band 17 on) by CELT in the same range coded frame. A change of mode is smoothed by a redundant CELT frame of 5 ms at
// the end of the frame before or at the start of the frame after (cross-faded by the square of the window over
// 2.5 ms), or, where none was sent, by a concealed frame of the old mode; a frame of SILK after one of hybrid lets
// CELT fade out by a frame of silence.
//
// The Ogg stream gives the OpusHead (version, channels, pre-skip, output gain, mapping), the OpusTags and the audio
// packets with the granule positions of the pages they complete on; of a chained stream only the first link is read.
// The decoded samples begin after the pre-skip; a page whose granule position lies beyond the samples decoded before
// it shows a gap, which is filled with silence; the granule position of the last page cuts off what the last packet
// decoded beyond the end. A packet that cannot be parsed or decoded is taken as lost and filled with silence of its
// length where that is known. The output gain of the header is applied as 2^(gain/256*log2(10)/20). The channels come
// out in the order of the file (that of RFC 7845, section 5.1.1.2, for family 1).
//
// The encoder writes the CELT mode of Opus: frames of 20 ms at 48 kHz, full band, at a constant bit rate, from
// interleaved samples of any rate and one to eight channels. Samples of another rate are resampled to 48 kHz first,
// by a windowed sinc (a Kaiser window, 24 zero crossings each side, cut off at 46 % of the lower of the two rates)
// centred on the time of each output sample, so that the resampling adds no delay; the output has
// ceil(input*48000/rate) samples. A sample that is not a number counts as zero, and all are held within +-64.
//
// One or two channels are one Opus stream (channel mapping family 0). Three to eight channels are several streams of
// mapping family 1 in the order of Vorbis: the front pair, the side pair and the rear pair each a coupled (stereo)
// stream, the centre, a rear centre and the LFE each a mono stream; the LFE is coded in the narrow band of 4 kHz. Of
// an Ogg packet all streams but the last are framed self-delimiting. The bit rate, for all channels together, is
// shared out among the streams by their weight - a coupled stream 1.6, a mono one 1, the LFE 0.3 - less the framing
// of the packets, and each stream carries its fraction of a byte from frame to frame, so that the rate comes out
// exact over time. A stream takes at least two bytes a frame, so that many channels at the lowest rates come out a
// little above it.
//
// The encoded stream begins with OpusHead alone on the first page, the pre-skip being the 120 samples of the overlap
// of the first frame, and OpusTags with the vendor "PasLLM" and the comments of the tags on pages of their own. An
// audio page ends at the latest after 50 packets (a second). The granule position of each audio page counts the
// samples at 48 kHz up to the end of its last packet, the pre-skip included; the last page has the flag of the end of
// the stream and the granule position pre-skip plus the count of the samples given (at 48 kHz), so that the decoder
// trims the padding of the last frame and the stream decodes to exactly the length given.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Ogg,
     PasLLM.Audio.Opus.RangeCoder,
     PasLLM.Audio.Opus.CELT,
     PasLLM.Audio.Opus.CELT.Encoder,
     PasLLM.Audio.Opus.SILK;

const // The rate of everything decoded here
      PasLLMOpusSampleRate=48000;

      // The most frames of a packet and the most samples of a packet (120 ms)
      PasLLMOpusMaximumFrames=48;
      PasLLMOpusMaximumPacketSamples=5760;

      // The most samples of a frame (60 ms of SILK)
      PasLLMOpusMaximumFrameSamples=2880;

      // The vendor the encoder writes into OpusTags
      PasLLMOpusVendor='PasLLM';

type TPasLLMOpusMode=
      (
       None,
       SILK,
       Hybrid,
       CELT
      );
     PPasLLMOpusMode=^TPasLLMOpusMode;

     TPasLLMOpusBandwidth=
      (
       None,
       Narrow,
       Medium,
       Wide,
       SuperWide,
       Full
      );
     PPasLLMOpusBandwidth=^TPasLLMOpusBandwidth;

     TPasLLMOpusFrameIntegers=array[0..PasLLMOpusMaximumFrames-1] of TPasLLMInt32;

     // A parsed packet: its table of contents and what it means, the offsets of its frames from its start and their
     // sizes, and the bytes it takes (for a self-delimited packet, where the next one begins)
     TPasLLMOpusPacket=record
      TableOfContents:TPasLLMUInt8;
      Mode:TPasLLMOpusMode;
      Bandwidth:TPasLLMOpusBandwidth;
      Stereo:boolean;
      FrameSize:TPasLLMInt32;
      CountFrames:TPasLLMInt32;
      Offsets:TPasLLMOpusFrameIntegers;
      Sizes:TPasLLMOpusFrameIntegers;
      Length:TPasLLMInt32;
     end;
     PPasLLMOpusPacket=^TPasLLMOpusPacket;

     TPasLLMOpusMapping=array[0..254] of TPasLLMUInt8;

     // The identification header (RFC 7845, section 5.1)
     TPasLLMOpusHead=record
      Version:TPasLLMInt32;
      Channels:TPasLLMInt32;
      PreSkip:TPasLLMInt32;
      InputSampleRate:TPasLLMUInt32;
      OutputGain:TPasLLMInt32;
      MappingFamily:TPasLLMInt32;
      Streams:TPasLLMInt32;
      CoupledStreams:TPasLLMInt32;
      Mapping:TPasLLMOpusMapping;
     end;
     PPasLLMOpusHead=^TPasLLMOpusHead;

     TPasLLMOpusDecoderValues=array of TPasLLMDouble;

     TPasLLMOpusTransitionBuffers=array[0..3] of TPasLLMOpusDecoderValues;

     { TPasLLMOpusStreamDecoder }

     // The decoder of one elementary stream of one or two channels
     TPasLLMOpusStreamDecoder=class
      private
       fChannels:TPasLLMInt32;
       fCELT:TPasLLMOpusCELTDecoder;
       fSILK:TPasLLMOpusSILKDecoder;
       fRangeDecoder:TPasLLMOpusRangeDecoder;
       // The parameters of the packet being decoded, the mode of the frame before, whether it ended in a redundant
       // CELT frame, the parameters SILK was last given
       fStreamChannels:TPasLLMInt32;
       fBandwidth:TPasLLMOpusBandwidth;
       fMode:TPasLLMOpusMode;
       fFrameSize:TPasLLMInt32;
       fPreviousMode:TPasLLMOpusMode;
       fPreviousRedundancy:boolean;
       fSILKChannels:TPasLLMInt32;
       fSILKRate:TPasLLMInt32;
       fLastPacketDuration:TPasLLMInt32;
       fWindow:TPasLLMOpusDecoderValues;
       fSILKOutput:TPasLLMOpusDecoderValues;
       fRedundantAudio:TPasLLMOpusDecoderValues;
       fTransitionBuffers:TPasLLMOpusTransitionBuffers;
       fTransitionDepth:TPasLLMInt32;
       procedure SmoothFade(const aInput1,aInput2,aOutput:PPasLLMDouble);
       function DecodeFrame(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;const aOutput:PPasLLMDouble;
                            const aFrameSize:TPasLLMInt32):TPasLLMInt32;
      public
       // A decoder that puts out aChannels (1 or 2)
       constructor Create(const aChannels:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Reset;
       // The packet aPacket, whose bytes begin at aData, into aOutput (at least aCapacity samples per channel,
       // interleaved); the samples per channel returned, -1 on an error
       function DecodePacket(const aPacket:TPasLLMOpusPacket;const aData:TPasLLMPointer;const aOutput:PPasLLMDouble;
                             const aCapacity:TPasLLMInt32):TPasLLMInt32;
       // aSamples (a multiple of 2.5 ms) concealed into aOutput
       function Conceal(const aOutput:PPasLLMDouble;const aSamples:TPasLLMInt32):TPasLLMInt32;
      public
       property Channels:TPasLLMInt32 read fChannels;
       property LastPacketDuration:TPasLLMInt32 read fLastPacketDuration;
     end;

     TPasLLMOpusStreamDecoders=array of TPasLLMOpusStreamDecoder;

     TPasLLMOpusStreamBuffers=array of TPasLLMOpusDecoderValues;

     { TPasLLMOpusMultistreamDecoder }

     // The decoder of the packets of an Ogg Opus stream of one or more elementary streams
     TPasLLMOpusMultistreamDecoder=class
      private
       fHead:TPasLLMOpusHead;
       fGain:TPasLLMDouble;
       fStreams:TPasLLMOpusStreamDecoders;
       fBuffers:TPasLLMOpusStreamBuffers;
      public
       // A decoder of the streams aHead gives, with the output gain of aHead
       constructor Create(const aHead:TPasLLMOpusHead); reintroduce;
       destructor Destroy; override;
       // The samples per channel of the packet at aData (the duration of its first stream), 0 where it does not parse
       function PacketSamples(const aData:TPasLLMPointer;const aLength:TPasLLMInt32):TPasLLMInt32;
       // The packet at aData into the channels of aOutput from aOffset on, each scaled by Gain (room for the packet
       // must be there); the samples per channel returned, -1 for a packet that does not decode
       function Decode(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;const aOutput:TPasLLMFloatDynamicArrayDynamicArray;
                       const aOffset:TPasLLMSizeInt):TPasLLMInt32;
      public
       property Head:TPasLLMOpusHead read fHead;
       // The linear factor the decoded samples are scaled by, from the output gain of the header
       property Gain:TPasLLMDouble read fGain write fGain;
     end;

     TPasLLMOpusEncoderValues=array of TPasLLMDouble;

     TPasLLMOpusEncoderChannelIndices=array[0..7] of TPasLLMInt32;

     TPasLLMOpusEncoderSources=array[0..1] of TPasLLMInt32;

     TPasLLMOpusEncoderChannelValues=array[0..7] of TPasLLMOpusEncoderValues;

     { TPasLLMOpusResampler }

     // A resampler of interleaved samples of any rate to 48 kHz by a windowed sinc, each output sample centred on its
     // own time. The kernel is tabulated finely and interpolated linearly; where the ratio of the rates reduces to at
     // most 4096 phases, the normalized weights of each phase are kept ready
     TPasLLMOpusResampler=class
      public
       const OutputRate=48000;
             ZeroCrossings=24;
             TableResolution=512;
             KaiserBeta=8.6;
             MaximumPhases=4096;
      private
       fChannels:TPasLLMInt32;
       fInputRate:TPasLLMInt32;
       fCutoff:TPasLLMDouble;
       fHalfWidth:TPasLLMDouble;
       fTaps:TPasLLMInt32;
       fTable:TPasLLMOpusEncoderValues;
       fWeights:TPasLLMOpusEncoderValues;
       // The phases: the output samples per period of the ratio and the input samples it spans, their weights one
       // phase after the other (none where they would be too many)
       fPhases:TPasLLMInt64;
       fPhaseStep:TPasLLMInt64;
       fPhaseWeights:TPasLLMOpusEncoderValues;
       // The input kept per channel, from the absolute index fHistoryStart on, fHistoryCount frames, the frames before
       // the first given as zeros
       fHistory:TPasLLMOpusEncoderChannelValues;
       fHistoryStart:TPasLLMInt64;
       fHistoryCount:TPasLLMInt64;
       fInputCount:TPasLLMInt64;
       fOutputCount:TPasLLMInt64;
       fFlushed:boolean;
       function Kernel(const aDistance:TPasLLMDouble):TPasLLMDouble;
       procedure AppendHistory(const aInput:PPasLLMDouble;const aFrames:TPasLLMInt32);
       function Produce(var aOutput:TPasLLMOpusEncoderValues;var aCount:TPasLLMInt32;const aFlush:boolean):TPasLLMInt32;
      public
       constructor Create(const aChannels,aInputRate:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // aFrames frames appended; the output samples whose input is complete are appended to aOutput behind aCount
       // frames, aCount grows by their count, which is returned
       function Process(const aInput:PPasLLMDouble;const aFrames:TPasLLMInt32;var aOutput:TPasLLMOpusEncoderValues;
                        var aCount:TPasLLMInt32):TPasLLMInt32;
       // The rest of the output, ceil(input*48000/rate) frames in all, the input padded with zeros
       function Flush(var aOutput:TPasLLMOpusEncoderValues;var aCount:TPasLLMInt32):TPasLLMInt32;
      public
       property OutputCount:TPasLLMInt64 read fOutputCount;
     end;

     // One Opus stream of an Ogg packet: its encoder, its one or two channels of the input, its byte of the table of
     // contents, its share of the bytes of a packet and the fraction of a byte carried on
     TPasLLMOpusEncoderStream=record
      Encoder:TPasLLMOpusCELTEncoder;
      Channels:TPasLLMInt32;
      Sources:TPasLLMOpusEncoderSources;
      TableOfContents:TPasLLMUInt8;
      BytesPerFrame:TPasLLMDouble;
      Carry:TPasLLMDouble;
     end;
     PPasLLMOpusEncoderStream=^TPasLLMOpusEncoderStream;

     TPasLLMOpusEncoderStreams=array of TPasLLMOpusEncoderStream;

     { TPasLLMOpusEncoder }

     // The writer of an Ogg Opus stream in the CELT mode into a byte buffer
     TPasLLMOpusEncoder=class
      public
       const OutputRate=48000;
             FrameSize=960;
             PreSkip=120;
             PacketsPerPage=50;
             MinimumBitRate=6000;
             MaximumBitRate=510000;
             MaximumChannels=8;
      private
       fOggWriter:TPasLLMOggWriter;
       fSampleRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fBitRate:TPasLLMInt32;
       fFamily:TPasLLMInt32;
       fCountStreams:TPasLLMInt32;
       fCountCoupled:TPasLLMInt32;
       fMapping:TPasLLMOpusEncoderChannelIndices;
       fStreams:TPasLLMOpusEncoderStreams;
       fResampler:TPasLLMOpusResampler;
       fResampled:TPasLLMOpusEncoderValues;
       // The frame being gathered at 48 kHz, one channel after the other, and how much of it is there
       fFrame:TPasLLMOpusEncoderValues;
       fFill:TPasLLMInt32;
       fStreamInput:TPasLLMOpusEncoderValues;
       fFrameBuffer:TPasLLMUInt8DynamicArray;
       // The packet held back until the next one shows whether it is the last
       fPacket:TPasLLMUInt8DynamicArray;
       fPacketSize:TPasLLMInt32;
       fPacketPending:boolean;
       fCountPackets:TPasLLMInt64;
       fPacketsOnPage:TPasLLMInt32;
       fTotalSamples:TPasLLMInt64;
       fFinished:boolean;
       procedure SetupLayout;
       procedure WriteHeaders(const aTags:TPasLLMAudioTags);
       procedure Append(const aInput:PPasLLMDouble;const aFrames:TPasLLMInt32);
       procedure EncodePacket;
       procedure WritePending(const aGranule:TPasLLMInt64;const aLast:boolean);
      public
       // A stream of aChannels (1 to 8) at aSampleRate at aBitRate bit/s for all channels together (held within 6000
       // to 510000), with aTags in OpusTags and aSerial as the serial number of its Ogg pages; raises EPasLLMAudio for
       // a channel count or rate that is not allowed
       constructor Create(const aSampleRate,aChannels,aBitRate:TPasLLMInt32;const aTags:TPasLLMAudioTags;
                          const aSerial:TPasLLMUInt32); reintroduce;
       destructor Destroy; override;
       // aFrames frames of interleaved samples, full scale at +-1.0
       procedure Write(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
       // The last packets and the page of the end of the stream, whose granule position trims to the length given
       procedure Finish;
       // The pages written so far
       function Output:TPasLLMUInt8DynamicArray;
      public
       property Streams:TPasLLMInt32 read fCountStreams;
       property CoupledStreams:TPasLLMInt32 read fCountCoupled;
       property TotalSamples:TPasLLMInt64 read fTotalSamples;
       property PacketsWritten:TPasLLMInt64 read fCountPackets;
     end;

// The packet of aLength bytes at aData parsed; aSelfDelimited for the framing of RFC 6716, appendix B
function PasLLMOpusParsePacket(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;const aSelfDelimited:boolean;
                               out aPacket:TPasLLMOpusPacket):boolean;

// The identification header of aLength bytes at aData; false with aMessage where it is not one that can be decoded
function PasLLMOpusParseHead(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;out aHead:TPasLLMOpusHead;
                             out aMessage:string):boolean;

// The whole Ogg Opus stream of aSize bytes at aData decoded at 48 kHz, in the channel order of the file, pre-skip and
// end trimming applied, output gain applied; false with aMessage on failure (no Opus stream, bad header, unsupported
// mapping, no packet that decodes), otherwise aMessage tells of damaged packets replaced by silence
function PasLLMOpusDecodeOgg(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;
                             out aMessage:string):boolean;

// Decodes Ogg Opus at 48 kHz: pre-skip removed, end trimmed by the last granule, output gain applied, channel mapping
// families 0, 1 and 255; false for anything malformed
function PasLLMDecodeOpus(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;

// Encodes Ogg Opus (CELT) at aBitRate bits per second from one to eight channels at any rate, resampled to 48 kHz
// where needed; false for audio that does not validate or has more than eight channels
function PasLLMEncodeOpus(const aAudio:TPasLLMAudioSamples;const aBitRate:TPasLLMInt32;const aTags:TPasLLMAudioTags;
                          out aData:TPasLLMUInt8DynamicArray):boolean;

implementation

const OpusFrameSize20=960;
      OpusFrameSize10=480;
      OpusFrameSize5=240;
      OpusFrameSize2Point5=120;

type TPasLLMOpusDoubleArray=array[0..65535] of TPasLLMDouble;
     PPasLLMOpusDoubleArray=^TPasLLMOpusDoubleArray;

     TPasLLMOpusSilence=array[0..1] of TPasLLMUInt8;

// A frame of CELT of two bytes that decodes as silence
const OpusSilenceFrame:TPasLLMOpusSilence=($ff,$ff);

// The size of a frame coded in one or two bytes; the bytes it takes, -1 where they are missing
function OpusParseSize(const aData:PPasLLMUInt8Array;const aLength:TPasLLMInt32;out aSize:TPasLLMInt32):TPasLLMInt32;
begin
 if aLength<1 then begin
  aSize:=-1;
  result:=-1;
 end else if aData^[0]<252 then begin
  aSize:=aData^[0];
  result:=1;
 end else if aLength<2 then begin
  aSize:=-1;
  result:=-1;
 end else begin
  aSize:=(4*aData^[1])+aData^[0];
  result:=2;
 end;
end;

function PasLLMOpusParsePacket(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;const aSelfDelimited:boolean;
                               out aPacket:TPasLLMOpusPacket):boolean;
var Data:PPasLLMUInt8Array;
    Position,Length,LastSize,Bytes,Count,Index,Configuration,Padding,Value,Skip:TPasLLMInt32;
    Header:TPasLLMUInt8;
    ConstantBitRate:boolean;
begin
 result:=false;
 FillChar(aPacket,SizeOf(TPasLLMOpusPacket),0);
 if (not assigned(aData)) or (aLength<1) then begin
  exit;
 end;
 Data:=aData;

 // The table of contents (section 3.1)
 aPacket.TableOfContents:=Data^[0];
 Configuration:=Data^[0] shr 3;
 aPacket.Stereo:=(Data^[0] and 4)<>0;
 case Configuration of
  0..11:begin
   aPacket.Mode:=TPasLLMOpusMode.SILK;
   case Configuration shr 2 of
    0:begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.Narrow;
    end;
    1:begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.Medium;
    end;
    else begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.Wide;
    end;
   end;
   if (Configuration and 3)=3 then begin
    aPacket.FrameSize:=2880;
   end else begin
    aPacket.FrameSize:=480 shl (Configuration and 3);
   end;
  end;
  12..15:begin
   aPacket.Mode:=TPasLLMOpusMode.Hybrid;
   if Configuration<14 then begin
    aPacket.Bandwidth:=TPasLLMOpusBandwidth.SuperWide;
   end else begin
    aPacket.Bandwidth:=TPasLLMOpusBandwidth.Full;
   end;
   aPacket.FrameSize:=480 shl (Configuration and 1);
  end;
  else begin
   aPacket.Mode:=TPasLLMOpusMode.CELT;
   case (Configuration-16) shr 2 of
    0:begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.Narrow;
    end;
    1:begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.Wide;
    end;
    2:begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.SuperWide;
    end;
    else begin
     aPacket.Bandwidth:=TPasLLMOpusBandwidth.Full;
    end;
   end;
   aPacket.FrameSize:=120 shl (Configuration and 3);
  end;
 end;

 // The frames (section 3.2)
 Position:=1;
 Length:=aLength-1;
 LastSize:=Length;
 ConstantBitRate:=false;
 Padding:=0;
 case Data^[0] and 3 of
  0:begin
   Count:=1;
  end;
  1:begin
   Count:=2;
   ConstantBitRate:=true;
   if not aSelfDelimited then begin
    if (Length and 1)<>0 then begin
     exit;
    end;
    LastSize:=Length div 2;
    aPacket.Sizes[0]:=LastSize;
   end;
  end;
  2:begin
   Count:=2;
   Bytes:=OpusParseSize(@Data^[Position],Length,Value);
   dec(Length,Bytes);
   if (Value<0) or (Value>Length) then begin
    exit;
   end;
   aPacket.Sizes[0]:=Value;
   inc(Position,Bytes);
   LastSize:=Length-Value;
  end;
  else begin
   if Length<1 then begin
    exit;
   end;
   Header:=Data^[Position];
   inc(Position);
   dec(Length);
   Count:=Header and $3f;
   if (Count<=0) or ((aPacket.FrameSize*Count)>PasLLMOpusMaximumPacketSamples) then begin
    exit;
   end;
   if (Header and $40)<>0 then begin
    repeat
     if Length<=0 then begin
      exit;
     end;
     Value:=Data^[Position];
     inc(Position);
     dec(Length);
     if Value=255 then begin
      Skip:=254;
     end else begin
      Skip:=Value;
     end;
     dec(Length,Skip);
     inc(Padding,Skip);
    until Value<>255;
   end;
   if Length<0 then begin
    exit;
   end;
   ConstantBitRate:=(Header and $80)=0;
   if not ConstantBitRate then begin
    LastSize:=Length;
    for Index:=0 to Count-2 do begin
     Bytes:=OpusParseSize(@Data^[Position],Length,Value);
     dec(Length,Bytes);
     if (Value<0) or (Value>Length) then begin
      exit;
     end;
     aPacket.Sizes[Index]:=Value;
     inc(Position,Bytes);
     dec(LastSize,Bytes+Value);
    end;
    if LastSize<0 then begin
     exit;
    end;
   end else if not aSelfDelimited then begin
    LastSize:=Length div Count;
    if (LastSize*Count)<>Length then begin
     exit;
    end;
    for Index:=0 to Count-2 do begin
     aPacket.Sizes[Index]:=LastSize;
    end;
   end;
  end;
 end;

 // The size of the last frame, explicit where self-delimited
 if aSelfDelimited then begin
  Bytes:=OpusParseSize(@Data^[Position],Length,Value);
  dec(Length,Bytes);
  if (Value<0) or (Value>Length) then begin
   exit;
  end;
  inc(Position,Bytes);
  aPacket.Sizes[Count-1]:=Value;
  if ConstantBitRate then begin
   if (Value*Count)>Length then begin
    exit;
   end;
   for Index:=0 to Count-2 do begin
    aPacket.Sizes[Index]:=Value;
   end;
  end else if (Bytes+Value)>LastSize then begin
   exit;
  end;
 end else begin
  if LastSize>1275 then begin
   exit;
  end;
  aPacket.Sizes[Count-1]:=LastSize;
 end;

 // Where the frames lie
 for Index:=0 to Count-1 do begin
  if (aPacket.Sizes[Index]>1275) or ((Position+aPacket.Sizes[Index])>aLength) then begin
   exit;
  end;
  aPacket.Offsets[Index]:=Position;
  inc(Position,aPacket.Sizes[Index]);
 end;
 aPacket.CountFrames:=Count;
 aPacket.Length:=Position+Padding;
 if aPacket.Length>aLength then begin
  exit;
 end;
 result:=true;

end;

function PasLLMOpusParseHead(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;out aHead:TPasLLMOpusHead;
                             out aMessage:string):boolean;
var Data:PPasLLMUInt8Array;
    Index:TPasLLMInt32;
begin

 result:=false;
 aMessage:='';
 FillChar(aHead,SizeOf(TPasLLMOpusHead),0);
 Data:=aData;
 if (not assigned(aData)) or (aLength<19) or (not CompareMem(aData,PAnsiChar('OpusHead'),8)) then begin
  aMessage:='The stream has no OpusHead';
  exit;
 end;

 // The fixed part
 aHead.Version:=Data^[8];
 if (aHead.Version shr 4)<>0 then begin
  aMessage:='The version '+IntToStr(aHead.Version)+' of the OpusHead is not supported';
  exit;
 end;
 aHead.Channels:=Data^[9];
 aHead.PreSkip:=PasLLMAudioRead16LE(@Data^[10]);
 aHead.InputSampleRate:=PasLLMAudioRead32LE(@Data^[12]);
 aHead.OutputGain:=TPasLLMInt16(PasLLMAudioRead16LE(@Data^[16]));
 aHead.MappingFamily:=Data^[18];
 if aHead.Channels=0 then begin
  aMessage:='The OpusHead gives no channels';
  exit;
 end;

 // The streams and the mapping of the channels to them
 case aHead.MappingFamily of
  0:begin
   if aHead.Channels>2 then begin
    aMessage:='Channel mapping family 0 allows one or two channels, not '+IntToStr(aHead.Channels);
    exit;
   end;
   aHead.Streams:=1;
   aHead.CoupledStreams:=aHead.Channels-1;
   for Index:=0 to aHead.Channels-1 do begin
    aHead.Mapping[Index]:=Index;
   end;
  end;
  1,255:begin
   if aLength<(21+aHead.Channels) then begin
    aMessage:='The channel mapping table of the OpusHead is cut short';
    exit;
   end;
   if (aHead.MappingFamily=1) and (aHead.Channels>8) then begin
    aMessage:='Channel mapping family 1 allows one to eight channels, not '+IntToStr(aHead.Channels);
    exit;
   end;
   aHead.Streams:=Data^[19];
   aHead.CoupledStreams:=Data^[20];
   if (aHead.Streams=0) or (aHead.CoupledStreams>aHead.Streams) or ((aHead.Streams+aHead.CoupledStreams)>255) then begin
    aMessage:='The OpusHead gives invalid stream counts';
    exit;
   end;
   for Index:=0 to aHead.Channels-1 do begin
    aHead.Mapping[Index]:=Data^[21+Index];
    if (aHead.Mapping[Index]<>255) and (aHead.Mapping[Index]>=(aHead.Streams+aHead.CoupledStreams)) then begin
     aMessage:='The channel mapping of the OpusHead points past its streams';
     exit;
    end;
   end;
  end;
  else begin
   aMessage:='Channel mapping family '+IntToStr(aHead.MappingFamily)+' is not supported';
   exit;
  end;
 end;
 result:=true;

end;

{ TPasLLMOpusStreamDecoder }

constructor TPasLLMOpusStreamDecoder.Create(const aChannels:TPasLLMInt32);
var Index:TPasLLMInt32;
begin
 inherited Create;
 fChannels:=Min(Max(aChannels,1),2);
 fCELT:=TPasLLMOpusCELTDecoder.Create(fChannels);
 fSILK:=TPasLLMOpusSILKDecoder.Create(fChannels);
 fRangeDecoder:=TPasLLMOpusRangeDecoder.Create;

 // The window of the cross-fades
 fWindow:=nil;
 SetLength(fWindow,PasLLMOpusCELTOverlap);
 for Index:=0 to PasLLMOpusCELTOverlap-1 do begin
  fWindow[Index]:=sin((0.5*pi)*sqr(sin(((0.5*pi)*(Index+0.5))/PasLLMOpusCELTOverlap)));
 end;

 // The buffers of the SILK output, of a redundant frame and of the concealed frames of the transitions
 fSILKOutput:=nil;
 fRedundantAudio:=nil;
 SetLength(fSILKOutput,(PasLLMOpusMaximumFrameSamples+OpusFrameSize10)*2);
 SetLength(fRedundantAudio,OpusFrameSize5*2);
 for Index:=0 to 3 do begin
  fTransitionBuffers[Index]:=nil;
  SetLength(fTransitionBuffers[Index],OpusFrameSize10*2);
 end;
 fTransitionDepth:=0;
 Reset;
end;

destructor TPasLLMOpusStreamDecoder.Destroy;
var Index:TPasLLMInt32;
begin
 FreeAndNil(fCELT);
 FreeAndNil(fSILK);
 FreeAndNil(fRangeDecoder);
 fWindow:=nil;
 fSILKOutput:=nil;
 fRedundantAudio:=nil;
 for Index:=0 to 3 do begin
  fTransitionBuffers[Index]:=nil;
 end;
 inherited Destroy;
end;

procedure TPasLLMOpusStreamDecoder.Reset;
begin
 fCELT.Reset;
 fCELT.DisableInversion:=fChannels=1;
 fSILK.Reset;
 fStreamChannels:=fChannels;
 fBandwidth:=TPasLLMOpusBandwidth.Full;
 fMode:=TPasLLMOpusMode.None;
 fFrameSize:=OpusFrameSize2Point5;
 fPreviousMode:=TPasLLMOpusMode.None;
 fPreviousRedundancy:=false;
 fSILKChannels:=fChannels;
 fSILKRate:=16000;
 fLastPacketDuration:=0;
end;

// The cross-fade over 2.5 ms from aInput1 into aInput2 by the square of the window
procedure TPasLLMOpusStreamDecoder.SmoothFade(const aInput1,aInput2,aOutput:PPasLLMDouble);
var Index,Channel,Position:TPasLLMInt32;
    Weight:TPasLLMDouble;
    Input1,Input2,Output:PPasLLMOpusDoubleArray;
begin
 Input1:=PPasLLMOpusDoubleArray(aInput1);
 Input2:=PPasLLMOpusDoubleArray(aInput2);
 Output:=PPasLLMOpusDoubleArray(aOutput);
 for Channel:=0 to fChannels-1 do begin
  for Index:=0 to OpusFrameSize2Point5-1 do begin
   Weight:=fWindow[Index]*fWindow[Index];
   Position:=(Index*fChannels)+Channel;
   Output^[Position]:=(Weight*Input2^[Position])+((1.0-Weight)*Input1^[Position]);
  end;
 end;
end;

// One frame (section 4.5): SILK, CELT or both, the redundant frames and the transitions between the modes; aData nil
// or one byte conceals; the samples per channel returned, -1 on an error
function TPasLLMOpusStreamDecoder.DecodeFrame(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;const aOutput:PPasLLMDouble;
                                              const aFrameSize:TPasLLMInt32):TPasLLMInt32;
var FrameSize,AudioSize,Length,Done,Count,Index,Channel,RedundancyBytes,StartBand,CELTFrameSize,InternalRate,Decoded,
    PayloadMilliseconds,Samples,TransitionLevel:TPasLLMInt32;
    Mode:TPasLLMOpusMode;
    Bandwidth:TPasLLMOpusBandwidth;
    Data:PPasLLMUInt8Array;
    Output:PPasLLMOpusDoubleArray;
    Transition,Redundancy,CELTToSILK,HaveData:boolean;
    Transitioned:PPasLLMOpusDoubleArray;
    Loss:TPasLLMOpusSILKLoss;
begin

 result:=-1;
 Output:=PPasLLMOpusDoubleArray(aOutput);
 FrameSize:=Min(aFrameSize,PasLLMOpusMaximumPacketSamples);
 if FrameSize<OpusFrameSize2Point5 then begin
  exit;
 end;
 Data:=aData;
 Length:=aLength;
 if Length<=1 then begin
  Data:=nil;
  FrameSize:=Min(FrameSize,fFrameSize);
 end;
 HaveData:=assigned(Data);

 // The mode of the frame, or of the frame before for a concealment, which runs on 2.5, 5, 10 or 20 ms
 if HaveData then begin
  AudioSize:=fFrameSize;
  Mode:=fMode;
  Bandwidth:=fBandwidth;
 end else begin
  AudioSize:=FrameSize;
  if fPreviousRedundancy then begin
   Mode:=TPasLLMOpusMode.CELT;
  end else begin
   Mode:=fPreviousMode;
  end;
  Bandwidth:=TPasLLMOpusBandwidth.None;
  if Mode=TPasLLMOpusMode.None then begin
   for Index:=0 to (AudioSize*fChannels)-1 do begin
    Output^[Index]:=0.0;
   end;
   result:=AudioSize;
   exit;
  end;
  if AudioSize>OpusFrameSize20 then begin
   Done:=0;
   while Done<AudioSize do begin
    Count:=DecodeFrame(nil,0,@Output^[Done*fChannels],Min(AudioSize-Done,OpusFrameSize20));
    if Count<=0 then begin
     exit;
    end;
    inc(Done,Count);
   end;
   result:=FrameSize;
   exit;
  end else if AudioSize<OpusFrameSize20 then begin
   if AudioSize>OpusFrameSize10 then begin
    AudioSize:=OpusFrameSize10;
   end else if (Mode<>TPasLLMOpusMode.SILK) and (AudioSize>OpusFrameSize5) and (AudioSize<OpusFrameSize10) then begin
    AudioSize:=OpusFrameSize5;
   end;
  end;
 end;
 if HaveData then begin
  fRangeDecoder.Start(Data,Length);
 end;

 // A change into or out of the CELT mode without a redundant frame: the old mode concealed for 5 ms
 Transition:=HaveData and (fPreviousMode<>TPasLLMOpusMode.None) and
             (((Mode=TPasLLMOpusMode.CELT) and (fPreviousMode<>TPasLLMOpusMode.CELT) and (not fPreviousRedundancy)) or
              ((Mode<>TPasLLMOpusMode.CELT) and (fPreviousMode=TPasLLMOpusMode.CELT)));
 Transitioned:=nil;
 TransitionLevel:=fTransitionDepth;
 if Transition and (Mode=TPasLLMOpusMode.CELT) and (TransitionLevel<4) then begin
  Transitioned:=@fTransitionBuffers[TransitionLevel][0];
  inc(fTransitionDepth);
  try
   DecodeFrame(nil,0,PPasLLMDouble(Transitioned),Min(OpusFrameSize5,AudioSize));
  finally
   dec(fTransitionDepth);
  end;
 end;
 if AudioSize>FrameSize then begin
  exit;
 end;
 FrameSize:=AudioSize;

 // SILK, 10 or 20 ms at a time
 if Mode<>TPasLLMOpusMode.CELT then begin
  if fPreviousMode=TPasLLMOpusMode.CELT then begin
   fSILK.Reset;
  end;
  PayloadMilliseconds:=Max(10,(1000*AudioSize) div PasLLMOpusSampleRate);
  if HaveData then begin
   fSILKChannels:=fStreamChannels;
   if Mode=TPasLLMOpusMode.SILK then begin
    case Bandwidth of
     TPasLLMOpusBandwidth.Narrow:begin
      InternalRate:=8000;
     end;
     TPasLLMOpusBandwidth.Medium:begin
      InternalRate:=12000;
     end;
     else begin
      InternalRate:=16000;
     end;
    end;
   end else begin
    InternalRate:=16000;
   end;
   fSILKRate:=InternalRate;
   Loss:=TPasLLMOpusSILKLoss.None;
  end else begin
   Loss:=TPasLLMOpusSILKLoss.Lost;
  end;
  Decoded:=0;
  while Decoded<FrameSize do begin
   if HaveData then begin
    if not fSILK.Decode(fRangeDecoder,Loss,Decoded=0,PayloadMilliseconds,fSILKChannels,fSILKRate,@fSILKOutput[Decoded*fChannels],
                        Samples) then begin
     exit;
    end;
   end else begin
    if not fSILK.Decode(nil,Loss,Decoded=0,PayloadMilliseconds,fSILKChannels,fSILKRate,@fSILKOutput[Decoded*fChannels],Samples) then begin
     Samples:=FrameSize-Decoded;
     for Index:=Decoded*fChannels to (FrameSize*fChannels)-1 do begin
      fSILKOutput[Index]:=0.0;
     end;
    end;
   end;
   if Samples<=0 then begin
    break;
   end;
   inc(Decoded,Samples);
  end;
 end;

 // A redundant CELT frame of 5 ms after the SILK part
 Redundancy:=false;
 CELTToSILK:=false;
 RedundancyBytes:=0;
 if HaveData and (Mode<>TPasLLMOpusMode.CELT) and
    (((fRangeDecoder.Tell+17)+(20*Ord(fMode=TPasLLMOpusMode.Hybrid)))<=(8*Length)) then begin
  if Mode=TPasLLMOpusMode.Hybrid then begin
   Redundancy:=fRangeDecoder.DecodeBitLogP(12);
  end else begin
   Redundancy:=true;
  end;
  if Redundancy then begin
   CELTToSILK:=fRangeDecoder.DecodeBitLogP(1);
   if Mode=TPasLLMOpusMode.Hybrid then begin
    RedundancyBytes:=TPasLLMInt32(fRangeDecoder.DecodeUInt(256))+2;
   end else begin
    RedundancyBytes:=Length-PasLLMAudioShiftRight32(fRangeDecoder.Tell+7,3);
   end;
   dec(Length,RedundancyBytes);
   if (Length*8)<fRangeDecoder.Tell then begin
    Length:=0;
    RedundancyBytes:=0;
    Redundancy:=false;
   end;
   fRangeDecoder.ShrinkStorage(RedundancyBytes);
  end;
 end;
 if Mode<>TPasLLMOpusMode.CELT then begin
  StartBand:=17;
 end else begin
  StartBand:=0;
 end;
 if Redundancy then begin
  Transition:=false;
 end;
 if Transition and (Mode<>TPasLLMOpusMode.CELT) and (TransitionLevel<4) then begin
  Transitioned:=@fTransitionBuffers[TransitionLevel][0];
  inc(fTransitionDepth);
  try
   DecodeFrame(nil,0,PPasLLMDouble(Transitioned),Min(OpusFrameSize5,AudioSize));
  finally
   dec(fTransitionDepth);
  end;
 end;
 if not assigned(Transitioned) then begin
  Transition:=false;
 end;

 // The bands CELT codes by the bandwidth, its channels
 case Bandwidth of
  TPasLLMOpusBandwidth.Narrow:begin
   fCELT.EndBand:=13;
  end;
  TPasLLMOpusBandwidth.Medium,TPasLLMOpusBandwidth.Wide:begin
   fCELT.EndBand:=17;
  end;
  TPasLLMOpusBandwidth.SuperWide:begin
   fCELT.EndBand:=19;
  end;
  TPasLLMOpusBandwidth.Full:begin
   fCELT.EndBand:=21;
  end;
  else begin
  end;
 end;
 fCELT.StreamChannels:=fStreamChannels;

 // The redundant frame of a change from CELT into SILK, decoded before the main frame
 if Redundancy and CELTToSILK then begin
  fCELT.StartBand:=0;
  fCELT.Decode(@Data^[Length],RedundancyBytes,OpusFrameSize5,@fRedundantAudio[0],false,nil);
 end;
 fCELT.StartBand:=StartBand;

 // CELT, or silence with the fade-out of CELT after a hybrid frame
 if Mode<>TPasLLMOpusMode.SILK then begin
  CELTFrameSize:=Min(OpusFrameSize20,FrameSize);
  if (Mode<>fPreviousMode) and (fPreviousMode<>TPasLLMOpusMode.None) and (not fPreviousRedundancy) then begin
   fCELT.Reset;
   fCELT.DisableInversion:=fChannels=1;
  end;
  if HaveData then begin
   if not fCELT.Decode(Data,Length,CELTFrameSize,aOutput,false,fRangeDecoder) then begin
    exit;
   end;
  end else begin
   if not fCELT.Decode(nil,0,CELTFrameSize,aOutput,false,nil) then begin
    exit;
   end;
  end;
 end else begin
  for Index:=0 to (FrameSize*fChannels)-1 do begin
   Output^[Index]:=0.0;
  end;
  if (fPreviousMode=TPasLLMOpusMode.Hybrid) and (not (Redundancy and CELTToSILK and fPreviousRedundancy)) then begin
   fCELT.StartBand:=0;
   fCELT.Decode(@OpusSilenceFrame[0],2,OpusFrameSize2Point5,aOutput,false,nil);
  end;
 end;
 if Mode<>TPasLLMOpusMode.CELT then begin
  for Index:=0 to (FrameSize*fChannels)-1 do begin
   Output^[Index]:=Output^[Index]+fSILKOutput[Index];
  end;
 end;

 // The redundant frame of a change from SILK into CELT, faded in over the end
 if Redundancy and (not CELTToSILK) then begin
  fCELT.Reset;
  fCELT.DisableInversion:=fChannels=1;
  fCELT.StartBand:=0;
  fCELT.Decode(@Data^[Length],RedundancyBytes,OpusFrameSize5,@fRedundantAudio[0],false,nil);
  SmoothFade(@Output^[fChannels*(FrameSize-OpusFrameSize2Point5)],@fRedundantAudio[fChannels*OpusFrameSize2Point5],
             @Output^[fChannels*(FrameSize-OpusFrameSize2Point5)]);
 end;

 // The redundant frame of a change from CELT into SILK at the start, where CELT ran before
 if Redundancy and CELTToSILK and ((fPreviousMode<>TPasLLMOpusMode.SILK) or fPreviousRedundancy) then begin
  for Channel:=0 to fChannels-1 do begin
   for Index:=0 to OpusFrameSize2Point5-1 do begin
    Output^[(fChannels*Index)+Channel]:=fRedundantAudio[(fChannels*Index)+Channel];
   end;
  end;
  SmoothFade(@fRedundantAudio[fChannels*OpusFrameSize2Point5],@Output^[fChannels*OpusFrameSize2Point5],
             @Output^[fChannels*OpusFrameSize2Point5]);
 end;

 // The concealed old mode cross-faded into the new one
 if Transition then begin
  if AudioSize>=OpusFrameSize5 then begin
   for Index:=0 to (fChannels*OpusFrameSize2Point5)-1 do begin
    Output^[Index]:=Transitioned^[Index];
   end;
   SmoothFade(@Transitioned^[fChannels*OpusFrameSize2Point5],@Output^[fChannels*OpusFrameSize2Point5],
              @Output^[fChannels*OpusFrameSize2Point5]);
  end else begin
   SmoothFade(PPasLLMDouble(Transitioned),aOutput,aOutput);
  end;
 end;
 fPreviousMode:=Mode;
 fPreviousRedundancy:=Redundancy and (not CELTToSILK);
 result:=AudioSize;

end;

function TPasLLMOpusStreamDecoder.DecodePacket(const aPacket:TPasLLMOpusPacket;const aData:TPasLLMPointer;const aOutput:PPasLLMDouble;
                                               const aCapacity:TPasLLMInt32):TPasLLMInt32;
var Index,Count:TPasLLMInt32;
    Output:PPasLLMOpusDoubleArray;
    Data:PPasLLMUInt8Array;
begin
 result:=-1;
 Output:=PPasLLMOpusDoubleArray(aOutput);
 Data:=aData;
 if (aPacket.CountFrames*aPacket.FrameSize)>aCapacity then begin
  exit;
 end;
 fMode:=aPacket.Mode;
 fBandwidth:=aPacket.Bandwidth;
 fFrameSize:=aPacket.FrameSize;
 if aPacket.Stereo then begin
  fStreamChannels:=2;
 end else begin
  fStreamChannels:=1;
 end;
 result:=0;
 for Index:=0 to aPacket.CountFrames-1 do begin
  Count:=DecodeFrame(@Data^[aPacket.Offsets[Index]],aPacket.Sizes[Index],@Output^[result*fChannels],aCapacity-result);
  if Count<0 then begin
   result:=-1;
   exit;
  end;
  inc(result,Count);
 end;
 fLastPacketDuration:=result;
end;

function TPasLLMOpusStreamDecoder.Conceal(const aOutput:PPasLLMDouble;const aSamples:TPasLLMInt32):TPasLLMInt32;
var Count:TPasLLMInt32;
    Output:PPasLLMOpusDoubleArray;
begin
 result:=0;
 Output:=PPasLLMOpusDoubleArray(aOutput);
 while result<aSamples do begin
  Count:=DecodeFrame(nil,0,@Output^[result*fChannels],aSamples-result);
  if Count<=0 then begin
   break;
  end;
  inc(result,Count);
 end;
 fLastPacketDuration:=result;
end;

{ TPasLLMOpusMultistreamDecoder }

constructor TPasLLMOpusMultistreamDecoder.Create(const aHead:TPasLLMOpusHead);
var Stream:TPasLLMInt32;
begin
 inherited Create;
 fHead:=aHead;
 if fHead.OutputGain<>0 then begin
  fGain:=Power(2.0,6.48814081e-4*fHead.OutputGain);
 end else begin
  fGain:=1.0;
 end;
 fStreams:=nil;
 fBuffers:=nil;
 SetLength(fStreams,fHead.Streams);
 SetLength(fBuffers,fHead.Streams);
 for Stream:=0 to fHead.Streams-1 do begin
  if Stream<fHead.CoupledStreams then begin
   fStreams[Stream]:=TPasLLMOpusStreamDecoder.Create(2);
   SetLength(fBuffers[Stream],PasLLMOpusMaximumPacketSamples*2);
  end else begin
   fStreams[Stream]:=TPasLLMOpusStreamDecoder.Create(1);
   SetLength(fBuffers[Stream],PasLLMOpusMaximumPacketSamples);
  end;
 end;
end;

destructor TPasLLMOpusMultistreamDecoder.Destroy;
var Stream:TPasLLMInt32;
begin
 for Stream:=0 to length(fStreams)-1 do begin
  FreeAndNil(fStreams[Stream]);
  fBuffers[Stream]:=nil;
 end;
 fStreams:=nil;
 fBuffers:=nil;
 inherited Destroy;
end;

function TPasLLMOpusMultistreamDecoder.PacketSamples(const aData:TPasLLMPointer;const aLength:TPasLLMInt32):TPasLLMInt32;
var Packet:TPasLLMOpusPacket;
begin
 if PasLLMOpusParsePacket(aData,aLength,fHead.Streams>1,Packet) then begin
  result:=Packet.CountFrames*Packet.FrameSize;
 end else begin
  result:=0;
 end;
end;

function TPasLLMOpusMultistreamDecoder.Decode(const aData:TPasLLMPointer;const aLength:TPasLLMInt32;
                                              const aOutput:TPasLLMFloatDynamicArrayDynamicArray;const aOffset:TPasLLMSizeInt):TPasLLMInt32;
var Stream,Channel,Index,Position,Remaining,Samples,Map,Source,Width:TPasLLMInt32;
    Packet:TPasLLMOpusPacket;
    Data:PPasLLMUInt8Array;
    Buffer:TPasLLMOpusDecoderValues;
    Target:TPasLLMFloatDynamicArray;
begin

 result:=-1;
 Data:=aData;
 Position:=0;
 Remaining:=aLength;
 Samples:=PasLLMOpusMaximumPacketSamples;

 // Each stream in turn, all but the last self-delimited
 for Stream:=0 to fHead.Streams-1 do begin
  if Remaining<=0 then begin
   exit;
  end;
  if not PasLLMOpusParsePacket(@Data^[Position],Remaining,Stream<(fHead.Streams-1),Packet) then begin
   exit;
  end;
  Samples:=fStreams[Stream].DecodePacket(Packet,@Data^[Position],@fBuffers[Stream][0],Samples);
  if Samples<=0 then begin
   exit;
  end;
  if Stream=0 then begin
   result:=Samples;
  end else if Samples<>result then begin
   result:=-1;
   exit;
  end;
  if Stream<(fHead.Streams-1) then begin
   inc(Position,Packet.Length);
   dec(Remaining,Packet.Length);
  end;
 end;
 if result<0 then begin
  exit;
 end;

 // The decoded channels to the channels of the file
 for Channel:=0 to fHead.Channels-1 do begin
  Target:=aOutput[Channel];
  Map:=fHead.Mapping[Channel];
  if Map=255 then begin
   for Index:=0 to result-1 do begin
    Target[aOffset+Index]:=0.0;
   end;
   continue;
  end;
  if Map<(2*fHead.CoupledStreams) then begin
   Stream:=Map shr 1;
   Source:=Map and 1;
   Width:=2;
  end else begin
   Stream:=Map-fHead.CoupledStreams;
   Source:=0;
   Width:=1;
  end;
  Buffer:=fBuffers[Stream];
  if fGain<>1.0 then begin
   for Index:=0 to result-1 do begin
    Target[aOffset+Index]:=Buffer[(Index*Width)+Source]*fGain;
   end;
  end else begin
   for Index:=0 to result-1 do begin
    Target[aOffset+Index]:=Buffer[(Index*Width)+Source];
   end;
  end;
 end;

end;

// Room for at least aCount samples in each channel, grown by doubling
procedure OpusEnsureCapacity(var aData:TPasLLMFloatDynamicArrayDynamicArray;const aChannels:TPasLLMInt32;const aCount:TPasLLMInt64);
var Channel:TPasLLMInt32;
begin
 for Channel:=0 to aChannels-1 do begin
  if length(aData[Channel])<aCount then begin
   SetLength(aData[Channel],TPasLLMSizeInt((aCount*2)+16));
  end;
 end;
end;

// The size of packet aIndex of aReader as the length of an Opus packet, zero for one of 2^31 bytes or more
function OpusPacketLength(const aReader:TPasLLMOggReader;const aIndex:TPasLLMInt32):TPasLLMInt32;
var Size:TPasLLMInt64;
begin
 Size:=aReader.Packets[aIndex].Size;
 if Size>TPasLLMInt64(High(TPasLLMInt32)) then begin
  result:=0;
 end else begin
  result:=TPasLLMInt32(Size);
 end;
end;

function PasLLMOpusDecodeOgg(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;
                             out aMessage:string):boolean;
const MaximumGap=TPasLLMInt64(PasLLMOpusSampleRate)*60;
var Reader:TPasLLMOggReader;
    Decoder:TPasLLMOpusMultistreamDecoder;
    Head:TPasLLMOpusHead;
    Data:TPasLLMFloatDynamicArrayDynamicArray;
    Pages:TPasLLMOggPages;
    Page:PPasLLMOggPage;
    PageIndex,PacketIndex,FirstPacket,Channel,Channels,Samples,Count,Errors,Decoded,Index,PacketLength:TPasLLMInt32;
    Position,PageSamples,PageStart,InitialPosition,PreviousGranule,EndLength,Gap,Length:TPasLLMInt64;
    FirstAudioPage,Trimmed:boolean;
    Target:TPasLLMFloatDynamicArray;
begin

 result:=false;
 aMessage:='';
 aAudio.SampleRate:=PasLLMOpusSampleRate;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 if (not assigned(aData)) or (aSize<=0) then begin
  aMessage:='No data';
  exit;
 end;
 Data:=nil;
 Reader:=TPasLLMOggReader.Create(aData,aSize,PasLLMOggCodecSignature(TPasLLMOggCodec.Opus),false);
 try

  // The headers
  if not Reader.Found then begin
   aMessage:='The data holds no Ogg Opus stream';
   exit;
  end;
  if Reader.CountPackets<2 then begin
   aMessage:='The Ogg Opus stream lacks its header packets';
   exit;
  end;
  if not PasLLMOpusParseHead(Reader.PacketData(0),OpusPacketLength(Reader,0),Head,aMessage) then begin
   exit;
  end;
  if (OpusPacketLength(Reader,1)<8) or (not CompareMem(Reader.PacketData(1),PAnsiChar('OpusTags'),8)) then begin
   aMessage:='The Ogg Opus stream lacks its OpusTags';
   exit;
  end;
  Channels:=Head.Channels;
  SetLength(Data,Channels);
  for Channel:=0 to Channels-1 do begin
   Data[Channel]:=nil;
  end;
  Pages:=Reader.Pages;

  Decoder:=TPasLLMOpusMultistreamDecoder.Create(Head);
  try
   Position:=0;
   InitialPosition:=0;
   PreviousGranule:=0;
   EndLength:=-1;
   FirstAudioPage:=true;
   Errors:=0;
   Decoded:=0;
   for PageIndex:=0 to Reader.CountPages-1 do begin
    Page:=@Pages[PageIndex];

    // The audio packets that complete on the page
    FirstPacket:=Max(Page^.FirstPacket,2);
    Count:=(Page^.FirstPacket+Page^.CountPackets)-FirstPacket;
    if Count<=0 then begin
     continue;
    end;
    PageSamples:=0;
    for PacketIndex:=FirstPacket to (FirstPacket+Count)-1 do begin
     inc(PageSamples,Decoder.PacketSamples(Reader.PacketData(PacketIndex),OpusPacketLength(Reader,PacketIndex)));
    end;

    // Where the page begins by its granule position: the start of the stream, or a gap after the page before, which
    // is filled with silence
    PageStart:=Page^.Granule-PageSamples;
    if FirstAudioPage then begin
     if (Page^.Granule>=0) and (PageStart>0) then begin
      InitialPosition:=PageStart;
     end;
     PreviousGranule:=InitialPosition;
     FirstAudioPage:=false;
    end else if (Page^.Granule>=0) and (PageStart>PreviousGranule) and ((PageStart-PreviousGranule)<=MaximumGap) then begin
     Gap:=PageStart-PreviousGranule;
     OpusEnsureCapacity(Data,Channels,Position+Gap);
     for Channel:=0 to Channels-1 do begin
      Target:=Data[Channel];
      for Index:=0 to TPasLLMInt32(Gap)-1 do begin
       Target[Position+Index]:=0.0;
      end;
     end;
     inc(Position,Gap);
     inc(PreviousGranule,Gap);
    end;

    // The packets, a packet that does not decode taken as silence of its length
    for PacketIndex:=FirstPacket to (FirstPacket+Count)-1 do begin
     OpusEnsureCapacity(Data,Channels,Position+PasLLMOpusMaximumPacketSamples);
     PacketLength:=OpusPacketLength(Reader,PacketIndex);
     Samples:=-1;
     if PacketLength>0 then begin
      Samples:=Decoder.Decode(Reader.PacketData(PacketIndex),PacketLength,Data,TPasLLMSizeInt(Position));
     end;
     if Samples<0 then begin
      inc(Errors);
      Samples:=Decoder.PacketSamples(Reader.PacketData(PacketIndex),PacketLength);
      for Channel:=0 to Channels-1 do begin
       Target:=Data[Channel];
       for Index:=0 to Samples-1 do begin
        Target[Position+Index]:=0.0;
       end;
      end;
     end else begin
      inc(Decoded);
     end;
     inc(Position,Samples);
    end;
    if Page^.Granule>=0 then begin
     PreviousGranule:=Max(PreviousGranule+PageSamples,Page^.Granule);
    end else begin
     inc(PreviousGranule,PageSamples);
    end;

    // The end of the stream trims what the last packets decoded beyond it
    if Page^.EndOfStream and (Page^.Granule>=0) then begin
     EndLength:=Page^.Granule-InitialPosition;
    end;

   end;
   if (Decoded=0) and (Errors>0) then begin
    aMessage:='No packet of the Ogg Opus stream could be decoded';
    exit;
   end;
  finally
   FreeAndNil(Decoder);
  end;

  // Pre-skip and end trimming
  Length:=Position;
  Trimmed:=false;
  if (EndLength>=0) and (EndLength<Length) then begin
   Length:=EndLength;
   Trimmed:=true;
  end;
  if Trimmed and (EndLength<Head.PreSkip) then begin
   aMessage:='The Ogg Opus stream ends before its pre-skip';
   exit;
  end;
  Length:=Max(0,Length-Head.PreSkip);

  // The channels one after the other
  aAudio.Channels:=Channels;
  aAudio.Frames:=TPasLLMSizeInt(Length);
  SetLength(aAudio.Samples,TPasLLMSizeInt(Length*Channels));
  for Channel:=0 to Channels-1 do begin
   if Length>0 then begin
    Move(Data[Channel][Head.PreSkip],aAudio.Samples[TPasLLMSizeInt(Channel*Length)],TPasLLMSizeInt(Length*SizeOf(TPasLLMFloat)));
   end;
   Data[Channel]:=nil;
  end;
  if Errors>0 then begin
   aMessage:=IntToStr(Errors)+' damaged packets were replaced by silence';
  end;
  result:=true;

 finally
  FreeAndNil(Reader);
  Data:=nil;
 end;

end;

function PasLLMDecodeOpus(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;
var Message:string;
begin
 try
  result:=PasLLMOpusDecodeOgg(aData,aSize,aAudio,Message);
 except
  result:=false;
 end;
 if not result then begin
  aAudio.SampleRate:=PasLLMOpusSampleRate;
  aAudio.Channels:=0;
  aAudio.Frames:=0;
  aAudio.Samples:=nil;
 end;
end;

type TPasLLMOpusLayout=record
      Streams:TPasLLMInt32;
      Coupled:TPasLLMInt32;
      LFE:TPasLLMInt32;
      Mapping:TPasLLMOpusEncoderChannelIndices;
     end;
     PPasLLMOpusLayout=^TPasLLMOpusLayout;

     TPasLLMOpusLayouts=array[1..8] of TPasLLMOpusLayout;

     TPasLLMOpusStreamWeights=array[0..7] of TPasLLMDouble;

// Per count of channels in the order of Vorbis: the streams, the coupled ones among them, the channel of the LFE (-1
// for none) and for each channel its decoded channel: 2s and 2s+1 for the coupled stream s, coupled+s for the mono
// stream s
const OpusLayouts:TPasLLMOpusLayouts=
       (
        (Streams:1;Coupled:0;LFE:-1;Mapping:(0,0,0,0,0,0,0,0)),
        (Streams:1;Coupled:1;LFE:-1;Mapping:(0,1,0,0,0,0,0,0)),
        (Streams:2;Coupled:1;LFE:-1;Mapping:(0,2,1,0,0,0,0,0)),
        (Streams:2;Coupled:2;LFE:-1;Mapping:(0,1,2,3,0,0,0,0)),
        (Streams:3;Coupled:2;LFE:-1;Mapping:(0,4,1,2,3,0,0,0)),
        (Streams:4;Coupled:2;LFE:5;Mapping:(0,4,1,2,3,5,0,0)),
        (Streams:5;Coupled:2;LFE:6;Mapping:(0,4,1,2,3,5,6,0)),
        (Streams:5;Coupled:3;LFE:7;Mapping:(0,6,1,2,3,4,5,7))
       );

      OpusConfigurationFullBand=31;
      OpusConfigurationNarrowBand=19;

// A sample held within +-64, zero for one that is not a number, so that broken input cannot upset the coder
function OpusSanitizedSample(const aValue:TPasLLMDouble):TPasLLMDouble;
begin
 if IsNan(aValue) then begin
  result:=0.0;
 end else if aValue>64.0 then begin
  result:=64.0;
 end else if aValue<-64.0 then begin
  result:=-64.0;
 end else begin
  result:=aValue;
 end;
end;

// The modified Bessel function of order zero
function OpusBesselI0(const aX:TPasLLMDouble):TPasLLMDouble;
var Term,Half:TPasLLMDouble;
    Index:TPasLLMInt32;
begin
 result:=1.0;
 Term:=1.0;
 Half:=aX*0.5;
 Index:=1;
 repeat
  Term:=Term*sqr(Half/Index);
  result:=result+Term;
  inc(Index);
 until Term<(1e-12*result);
end;

// The sum of the products of aCount pairs, in four sums of every fourth
function OpusDotProduct(const aA,aB:PPasLLMOpusDoubleArray;const aCount:TPasLLMInt32):TPasLLMDouble;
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

{ TPasLLMOpusResampler }

constructor TPasLLMOpusResampler.Create(const aChannels,aInputRate:TPasLLMInt32);
var Index,Count,Phase,Tap,Half:TPasLLMInt32;
    Distance,Argument,Ratio,Window,Normalization,Sum,Value:TPasLLMDouble;
    Divisor,Rest,Other:TPasLLMInt64;
begin
 inherited Create;
 fChannels:=aChannels;
 fInputRate:=aInputRate;

 // The cut-off in cycles per input sample, the half width of the kernel in input samples
 fCutoff:=0.46*Min(1.0,OutputRate/fInputRate);
 fHalfWidth:=ZeroCrossings/(2.0*fCutoff);
 fTaps:=2*Ceil(fHalfWidth);
 Half:=fTaps shr 1;

 // The kernel 2fc*sinc(2fc*d) in the Kaiser window over 0 <= d <= the half width
 Count:=Ceil(fHalfWidth*TableResolution)+2;
 fTable:=nil;
 SetLength(fTable,Count+1);
 Normalization:=OpusBesselI0(KaiserBeta);
 for Index:=0 to Count do begin
  Distance:=Index/TableResolution;
  if Distance>=fHalfWidth then begin
   fTable[Index]:=0.0;
  end else begin
   Ratio:=Distance/fHalfWidth;
   Window:=OpusBesselI0(KaiserBeta*sqrt(1.0-(Ratio*Ratio)))/Normalization;
   Argument:=((2.0*pi)*fCutoff)*Distance;
   if Index=0 then begin
    fTable[Index]:=(2.0*fCutoff)*Window;
   end else begin
    fTable[Index]:=((2.0*fCutoff)*(sin(Argument)/Argument))*Window;
   end;
  end;
 end;
 fWeights:=nil;
 SetLength(fWeights,fTaps);

 // The ratio of the rates reduced: output m lies at m*fPhaseStep/fPhases input samples; the weights of each phase,
 // summed to one, where there are not too many of them
 Divisor:=OutputRate;
 Other:=fInputRate;
 while Other<>0 do begin
  Rest:=Divisor mod Other;
  Divisor:=Other;
  Other:=Rest;
 end;
 fPhases:=OutputRate div Divisor;
 fPhaseStep:=fInputRate div Divisor;
 fPhaseWeights:=nil;
 if fPhases<=MaximumPhases then begin
  SetLength(fPhaseWeights,TPasLLMSizeInt(fPhases*fTaps));
  for Phase:=0 to TPasLLMInt32(fPhases)-1 do begin
   Sum:=0.0;
   for Tap:=0 to fTaps-1 do begin
    Value:=Kernel((((Phase/fPhases)+Half)-1)-Tap);
    fPhaseWeights[(Phase*fTaps)+Tap]:=Value;
    Sum:=Sum+Value;
   end;
   if Sum<>0.0 then begin
    for Tap:=0 to fTaps-1 do begin
     fPhaseWeights[(Phase*fTaps)+Tap]:=fPhaseWeights[(Phase*fTaps)+Tap]/Sum;
    end;
   end;
  end;
 end;

 // The history begins with zeros before the first frame given
 for Index:=0 to 7 do begin
  fHistory[Index]:=nil;
 end;
 for Index:=0 to fChannels-1 do begin
  SetLength(fHistory[Index],fTaps+8192);
  FillChar(fHistory[Index][0],fTaps*SizeOf(TPasLLMDouble),0);
 end;
 fHistoryStart:=-fTaps;
 fHistoryCount:=fTaps;
 fInputCount:=0;
 fOutputCount:=0;
 fFlushed:=false;
end;

destructor TPasLLMOpusResampler.Destroy;
var Index:TPasLLMInt32;
begin
 fTable:=nil;
 fWeights:=nil;
 fPhaseWeights:=nil;
 for Index:=0 to 7 do begin
  fHistory[Index]:=nil;
 end;
 inherited Destroy;
end;

function TPasLLMOpusResampler.Kernel(const aDistance:TPasLLMDouble):TPasLLMDouble;
var Position:TPasLLMDouble;
    Index:TPasLLMInt32;
begin
 Position:=abs(aDistance)*TableResolution;
 Index:=trunc(Position);
 if Index>=(length(fTable)-1) then begin
  result:=0.0;
 end else begin
  result:=fTable[Index]+((fTable[Index+1]-fTable[Index])*(Position-Index));
 end;
end;

// aFrames interleaved frames behind the history, each channel apart, zeros where aInput is nil
procedure TPasLLMOpusResampler.AppendHistory(const aInput:PPasLLMDouble;const aFrames:TPasLLMInt32);
var Channel,Index:TPasLLMInt32;
    Source:PPasLLMOpusDoubleArray;
begin
 if (fHistoryCount+aFrames)>length(fHistory[0]) then begin
  for Channel:=0 to fChannels-1 do begin
   SetLength(fHistory[Channel],TPasLLMSizeInt((fHistoryCount+aFrames)*2));
  end;
 end;
 Source:=PPasLLMOpusDoubleArray(aInput);
 for Channel:=0 to fChannels-1 do begin
  if assigned(Source) then begin
   for Index:=0 to aFrames-1 do begin
    fHistory[Channel][fHistoryCount+Index]:=OpusSanitizedSample(Source^[(Index*fChannels)+Channel]);
   end;
  end else begin
   FillChar(fHistory[Channel][fHistoryCount],aFrames*SizeOf(TPasLLMDouble),0);
  end;
 end;
 inc(fHistoryCount,aFrames);
end;

// The output samples that can be made: each from the taps around its time t=m*rate/48000, the weights summed to one;
// without aFlush only where all input it needs is there, with it up to the full count
function TPasLLMOpusResampler.Produce(var aOutput:TPasLLMOpusEncoderValues;var aCount:TPasLLMInt32;const aFlush:boolean):TPasLLMInt32;
var Total,Position,Product,Phase,Keep:TPasLLMInt64;
    Half,Tap,Channel,Offset:TPasLLMInt32;
    Sum,Value:TPasLLMDouble;
    Weights,Data:PPasLLMOpusDoubleArray;
begin

 result:=0;
 Half:=fTaps shr 1;
 Total:=((fInputCount*OutputRate)+(fInputRate-1)) div fInputRate;
 if aFlush and (not fFlushed) then begin
  AppendHistory(nil,fTaps+2);
  fFlushed:=true;
 end;
 while true do begin

  if aFlush and (fOutputCount>=Total) then begin
   break;
  end;
  Product:=fOutputCount*fPhaseStep;
  Position:=Product div fPhases;
  Phase:=Product mod fPhases;
  if (not aFlush) and ((Position+Half)>=fInputCount) then begin
   break;
  end;

  // The weights of the taps from Position-Half+1 to Position+Half
  if length(fPhaseWeights)>0 then begin
   Weights:=@fPhaseWeights[Phase*fTaps];
  end else begin
   Sum:=0.0;
   for Tap:=0 to fTaps-1 do begin
    Value:=Kernel((((Phase/fPhases)+Half)-1)-Tap);
    fWeights[Tap]:=Value;
    Sum:=Sum+Value;
   end;
   if Sum<>0.0 then begin
    for Tap:=0 to fTaps-1 do begin
     fWeights[Tap]:=fWeights[Tap]/Sum;
    end;
   end;
   Weights:=@fWeights[0];
  end;

  // The output sample of each channel
  if length(aOutput)<((aCount+1)*fChannels) then begin
   SetLength(aOutput,(((aCount+1)*fChannels)*2)+(4096*fChannels));
  end;
  Offset:=TPasLLMInt32(((Position-Half)+1)-fHistoryStart);
  for Channel:=0 to fChannels-1 do begin
   Data:=@fHistory[Channel][Offset];
   aOutput[(aCount*fChannels)+Channel]:=OpusDotProduct(Weights,Data,fTaps);
  end;
  inc(aCount);
  inc(fOutputCount);
  inc(result);

 end;

 // The input no output needs any more let go
 Product:=fOutputCount*fPhaseStep;
 Keep:=(((Product div fPhases)-Half)+1)-fHistoryStart;
 if Keep>8192 then begin
  Keep:=Min(Keep,fHistoryCount);
  for Channel:=0 to fChannels-1 do begin
   Move(fHistory[Channel][Keep],fHistory[Channel][0],TPasLLMSizeInt((fHistoryCount-Keep)*SizeOf(TPasLLMDouble)));
  end;
  inc(fHistoryStart,Keep);
  dec(fHistoryCount,Keep);
 end;

end;

function TPasLLMOpusResampler.Process(const aInput:PPasLLMDouble;const aFrames:TPasLLMInt32;var aOutput:TPasLLMOpusEncoderValues;
                                      var aCount:TPasLLMInt32):TPasLLMInt32;
begin
 if (aFrames>0) and (not fFlushed) then begin
  AppendHistory(aInput,aFrames);
  inc(fInputCount,aFrames);
 end;
 result:=Produce(aOutput,aCount,false);
end;

function TPasLLMOpusResampler.Flush(var aOutput:TPasLLMOpusEncoderValues;var aCount:TPasLLMInt32):TPasLLMInt32;
begin
 result:=Produce(aOutput,aCount,true);
end;

{ TPasLLMOpusEncoder }

constructor TPasLLMOpusEncoder.Create(const aSampleRate,aChannels,aBitRate:TPasLLMInt32;const aTags:TPasLLMAudioTags;
                                      const aSerial:TPasLLMUInt32);
begin
 inherited Create;
 if (aChannels<1) or (aChannels>MaximumChannels) then begin
  raise EPasLLMAudio.Create('Opus: 1 to 8 channels');
 end;
 if aSampleRate<1 then begin
  raise EPasLLMAudio.Create('Opus: a sample rate above zero');
 end;
 fSampleRate:=aSampleRate;
 fChannels:=aChannels;
 fBitRate:=Min(Max(aBitRate,MinimumBitRate),MaximumBitRate);
 fStreams:=nil;
 fResampler:=nil;
 fResampled:=nil;
 fFrame:=nil;
 fStreamInput:=nil;
 fFrameBuffer:=nil;
 fPacket:=nil;
 fFill:=0;
 fPacketSize:=0;
 fPacketPending:=false;
 fCountPackets:=0;
 fPacketsOnPage:=0;
 fTotalSamples:=0;
 fFinished:=false;
 SetupLayout;
 SetLength(fFrame,fChannels*FrameSize);
 SetLength(fStreamInput,2*FrameSize);
 SetLength(fFrameBuffer,TPasLLMOpusCELTEncoder.MaximumFrameBytes+16);
 SetLength(fPacket,fCountStreams*(TPasLLMOpusCELTEncoder.MaximumFrameBytes+4));
 if fSampleRate<>OutputRate then begin
  fResampler:=TPasLLMOpusResampler.Create(fChannels,fSampleRate);
 end;
 fOggWriter:=TPasLLMOggWriter.Create(aSerial);
 WriteHeaders(aTags);
end;

destructor TPasLLMOpusEncoder.Destroy;
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(fStreams)-1 do begin
  FreeAndNil(fStreams[Index].Encoder);
 end;
 fStreams:=nil;
 FreeAndNil(fResampler);
 FreeAndNil(fOggWriter);
 fResampled:=nil;
 fFrame:=nil;
 fStreamInput:=nil;
 fFrameBuffer:=nil;
 fPacket:=nil;
 inherited Destroy;
end;

// The streams of the count of channels, their channels of the input, their bands and their shares of the bytes of a
// packet
procedure TPasLLMOpusEncoder.SetupLayout;
var Layout:PPasLLMOpusLayout;
    Stream:PPasLLMOpusEncoderStream;
    Channel,Decoded,StreamIndex,EndBand:TPasLLMInt32;
    Weights:TPasLLMOpusStreamWeights;
    SumWeights,PacketBytes,Overhead,Share:TPasLLMDouble;
    SingleShare:TPasLLMFloat;
begin

 // The streams and the channels of each
 FillChar(Weights,SizeOf(TPasLLMOpusStreamWeights),0);
 Layout:=@OpusLayouts[fChannels];
 fCountStreams:=Layout^.Streams;
 fCountCoupled:=Layout^.Coupled;
 fMapping:=Layout^.Mapping;
 if fChannels<=2 then begin
  fFamily:=0;
 end else begin
  fFamily:=1;
 end;
 SetLength(fStreams,fCountStreams);
 for StreamIndex:=0 to fCountStreams-1 do begin
  Stream:=@fStreams[StreamIndex];
  Stream^.Encoder:=nil;
  if StreamIndex<fCountCoupled then begin
   Stream^.Channels:=2;
  end else begin
   Stream^.Channels:=1;
  end;
  Stream^.Sources[0]:=0;
  Stream^.Sources[1]:=0;
  Stream^.Carry:=0.0;
  Weights[StreamIndex]:=1.0;
 end;
 for Channel:=0 to fChannels-1 do begin
  Decoded:=fMapping[Channel];
  if Decoded<(2*fCountCoupled) then begin
   fStreams[Decoded shr 1].Sources[Decoded and 1]:=Channel;
   Weights[Decoded shr 1]:=1.6;
  end else begin
   fStreams[Decoded-fCountCoupled].Sources[0]:=Channel;
   if Channel=Layout^.LFE then begin
    Weights[Decoded-fCountCoupled]:=0.3;
   end;
  end;
 end;

 // The bytes of a packet less the bytes of the tables of contents and of the lengths, shared out
 PacketBytes:=fBitRate/(8.0*(OutputRate/FrameSize));
 SumWeights:=0.0;
 for StreamIndex:=0 to fCountStreams-1 do begin
  SumWeights:=SumWeights+Weights[StreamIndex];
 end;
 Overhead:=fCountStreams;
 for StreamIndex:=0 to fCountStreams-2 do begin
  Share:=((PacketBytes-(2*fCountStreams))*Weights[StreamIndex])/SumWeights;
  if Share>=252.0 then begin
   Overhead:=Overhead+2.0;
  end else begin
   Overhead:=Overhead+1.0;
  end;
 end;
 for StreamIndex:=0 to fCountStreams-1 do begin
  Stream:=@fStreams[StreamIndex];

  // The share of the stream, at least two bytes and at most a whole frame, held in single precision
  Share:=((PacketBytes-Overhead)*Weights[StreamIndex])/SumWeights;
  Share:=Max(Share,2.0);
  if Share>TPasLLMOpusCELTEncoder.MaximumFrameBytes then begin
   Share:=TPasLLMOpusCELTEncoder.MaximumFrameBytes;
  end;
  SingleShare:=Share;
  Stream^.BytesPerFrame:=SingleShare;

  // Its bands, its table of contents and its encoder
  EndBand:=TPasLLMOpusCELTEncoder.CountBands;
  Stream^.TableOfContents:=OpusConfigurationFullBand shl 3;
  if (fFamily=1) and (Stream^.Channels=1) and (Stream^.Sources[0]=Layout^.LFE) then begin
   EndBand:=13;
   Stream^.TableOfContents:=OpusConfigurationNarrowBand shl 3;
  end;
  if Stream^.Channels=2 then begin
   Stream^.TableOfContents:=Stream^.TableOfContents or 4;
  end;
  Stream^.Encoder:=TPasLLMOpusCELTEncoder.Create(Stream^.Channels,EndBand);

 end;

end;

// OpusHead alone on the first page, OpusTags on the pages after it
procedure TPasLLMOpusEncoder.WriteHeaders(const aTags:TPasLLMAudioTags);
var Bytes:TPasLLMUInt8DynamicArray;
    Count,Index,CharIndex:TPasLLMInt32;
    Comments:TPasLLMAudioTagComments;
    Entry,Name:TPasLLMUTF8String;

 procedure PutByte(const aValue:TPasLLMUInt32);
 begin
  if Count>=length(Bytes) then begin
   SetLength(Bytes,(Count*2)+256);
  end;
  Bytes[Count]:=TPasLLMUInt8(aValue);
  inc(Count);
 end;

 procedure PutLittle16(const aValue:TPasLLMUInt32);
 begin
  PutByte(aValue and $ff);
  PutByte((aValue shr 8) and $ff);
 end;

 procedure PutLittle32(const aValue:TPasLLMUInt32);
 begin
  PutLittle16(aValue and $ffff);
  PutLittle16(aValue shr 16);
 end;

 procedure PutText(const aText:TPasLLMUTF8String);
 var TextIndex:TPasLLMInt32;
 begin
  for TextIndex:=1 to length(aText) do begin
   PutByte(ord(aText[TextIndex]));
  end;
 end;

begin
 Bytes:=nil;

 // The identification header
 Count:=0;
 PutText('OpusHead');
 PutByte(1);
 PutByte(fChannels);
 PutLittle16(PreSkip);
 PutLittle32(TPasLLMUInt32(fSampleRate));
 PutLittle16(0);
 PutByte(fFamily);
 if fFamily<>0 then begin
  PutByte(fCountStreams);
  PutByte(fCountCoupled);
  for Index:=0 to fChannels-1 do begin
   PutByte(fMapping[Index]);
  end;
 end;
 fOggWriter.WritePacket(@Bytes[0],Count,0,true);

 // The comment header: the vendor, then NAME=value, the name of ASCII without "="
 Count:=0;
 PutText('OpusTags');
 PutLittle32(length(PasLLMOpusVendor));
 PutText(PasLLMOpusVendor);
 Comments:=PasLLMAudioTagsComments(aTags);
 PutLittle32(length(Comments));
 for Index:=0 to length(Comments)-1 do begin
  Name:=Comments[Index].Name;
  for CharIndex:=1 to length(Name) do begin
   if (Name[CharIndex]<' ') or (Name[CharIndex]>'}') or (Name[CharIndex]='=') then begin
    Name[CharIndex]:='_';
   end;
  end;
  Entry:=(Name+'=')+Comments[Index].Value;
  PutLittle32(length(Entry));
  PutText(Entry);
 end;
 fOggWriter.WritePacket(@Bytes[0],Count,0,true);
 Bytes:=nil;

end;

// Samples at 48 kHz into the frame, each full frame coded
procedure TPasLLMOpusEncoder.Append(const aInput:PPasLLMDouble;const aFrames:TPasLLMInt32);
var Taken,Count,Index,Channel,SourceIndex:TPasLLMInt32;
    Source:PPasLLMOpusDoubleArray;
begin
 Source:=PPasLLMOpusDoubleArray(aInput);
 SourceIndex:=0;
 Taken:=0;
 while Taken<aFrames do begin
  Count:=Min(aFrames-Taken,FrameSize-fFill);
  for Index:=0 to Count-1 do begin
   for Channel:=0 to fChannels-1 do begin
    fFrame[((Channel*FrameSize)+fFill)+Index]:=OpusSanitizedSample(Source^[SourceIndex]);
    inc(SourceIndex);
   end;
  end;
  inc(fFill,Count);
  inc(Taken,Count);
  if fFill=FrameSize then begin
   EncodePacket;
   fFill:=0;
  end;
 end;
 inc(fTotalSamples,aFrames);
end;

// The frame coded by each stream into one Ogg packet, the packet before it written out
procedure TPasLLMOpusEncoder.EncodePacket;
var StreamIndex,Channel,FrameBytes,Size,Offset:TPasLLMInt32;
    Budget:TPasLLMDouble;
    Stream:PPasLLMOpusEncoderStream;
begin
 if fPacketPending then begin
  WritePending(fCountPackets*FrameSize,false);
 end;
 Offset:=0;
 for StreamIndex:=0 to fCountStreams-1 do begin
  Stream:=@fStreams[StreamIndex];

  // The bytes of this frame: the share and the fraction carried
  Budget:=Stream^.BytesPerFrame+Stream^.Carry;
  FrameBytes:=Min(Max(trunc(Budget),2),TPasLLMOpusCELTEncoder.MaximumFrameBytes);
  Stream^.Carry:=Budget-FrameBytes;
  for Channel:=0 to Stream^.Channels-1 do begin
   Move(fFrame[Stream^.Sources[Channel]*FrameSize],fStreamInput[Channel*FrameSize],FrameSize*SizeOf(TPasLLMDouble));
  end;
  Size:=Stream^.Encoder.EncodeFrame(@fStreamInput[0],FrameBytes,@fFrameBuffer[0]);

  // The table of contents, the length where the framing is self-delimiting, the frame
  fPacket[Offset]:=Stream^.TableOfContents;
  inc(Offset);
  if StreamIndex<(fCountStreams-1) then begin
   if Size<252 then begin
    fPacket[Offset]:=TPasLLMUInt8(Size);
    inc(Offset);
   end else begin
    fPacket[Offset]:=TPasLLMUInt8(252+(Size and 3));
    fPacket[Offset+1]:=TPasLLMUInt8((Size-(252+(Size and 3))) shr 2);
    inc(Offset,2);
   end;
  end;
  Move(fFrameBuffer[0],fPacket[Offset],Size);
  inc(Offset,Size);

 end;
 fPacketSize:=Offset;
 fPacketPending:=true;
 inc(fCountPackets);
end;

// The packet held back written; a page ends at the latest after a second of packets, for seeking
procedure TPasLLMOpusEncoder.WritePending(const aGranule:TPasLLMInt64;const aLast:boolean);
var Pages:TPasLLMInt64;
begin
 if fPacketPending then begin
  Pages:=fOggWriter.PagesWritten;
  fOggWriter.WritePacket(@fPacket[0],fPacketSize,aGranule,false,aLast);
  fPacketPending:=false;
  if fOggWriter.PagesWritten<>Pages then begin
   fPacketsOnPage:=0;
  end else begin
   inc(fPacketsOnPage);
  end;
  if (not aLast) and (fPacketsOnPage>=PacketsPerPage) then begin
   fOggWriter.Flush;
   fPacketsOnPage:=0;
  end;
 end;
end;

procedure TPasLLMOpusEncoder.Write(const aSamples:PPasLLMDouble;const aFrames:TPasLLMInt32);
var Count:TPasLLMInt32;
begin
 if fFinished or (aFrames<=0) then begin
  exit;
 end;
 if assigned(fResampler) then begin
  Count:=0;
  fResampler.Process(aSamples,aFrames,fResampled,Count);
  if Count>0 then begin
   Append(@fResampled[0],Count);
  end;
 end else begin
  Append(aSamples,aFrames);
 end;
end;

procedure TPasLLMOpusEncoder.Finish;
var Count,Channel:TPasLLMInt32;
    Needed:TPasLLMInt64;
begin

 if fFinished then begin
  exit;
 end;
 fFinished:=true;
 if assigned(fResampler) then begin
  Count:=0;
  fResampler.Flush(fResampled,Count);
  if Count>0 then begin
   Append(@fResampled[0],Count);
  end;
 end;

 // Frames padded with zeros until the decoder has put out the pre-skip and every sample given
 Needed:=((PreSkip+fTotalSamples)+(FrameSize-1)) div FrameSize;
 while fCountPackets<Needed do begin
  for Channel:=0 to fChannels-1 do begin
   if fFill<FrameSize then begin
    FillChar(fFrame[(Channel*FrameSize)+fFill],(FrameSize-fFill)*SizeOf(TPasLLMDouble),0);
   end;
  end;
  EncodePacket;
  fFill:=0;
 end;
 WritePending(PreSkip+fTotalSamples,true);

end;

function TPasLLMOpusEncoder.Output:TPasLLMUInt8DynamicArray;
begin
 result:=fOggWriter.Output;
end;

// A serial number for the Ogg pages of a new stream, from the time and the address of aSalt
function OpusSerialNumber(const aSalt:TPasLLMPointer):TPasLLMUInt32;
var Time:TPasLLMInt64;
begin
 Time:=trunc(Now*86400000.0);
 result:=TPasLLMUInt32(Time) xor TPasLLMUInt32(TPasLLMUInt64(Time) shr 32);
 result:=TPasLLMUInt32(result*TPasLLMUInt32($9e3779b1)) xor TPasLLMUInt32(TPasLLMPtrUInt(aSalt) shr 4);
end;

function PasLLMEncodeOpus(const aAudio:TPasLLMAudioSamples;const aBitRate:TPasLLMInt32;const aTags:TPasLLMAudioTags;
                          out aData:TPasLLMUInt8DynamicArray):boolean;
const ChunkFrames=4096;
var Encoder:TPasLLMOpusEncoder;
    Interleaved:TPasLLMOpusEncoderValues;
    Position:TPasLLMSizeInt;
    Count,Channel,Index:TPasLLMInt32;
    Source:PPasLLMFloatArray;
begin
 result:=false;
 aData:=nil;
 try

  // The audio checked, the encoder made
  aAudio.Validate;
  if aAudio.Channels>TPasLLMOpusEncoder.MaximumChannels then begin
   exit;
  end;
  Interleaved:=nil;
  Encoder:=TPasLLMOpusEncoder.Create(aAudio.SampleRate,aAudio.Channels,aBitRate,aTags,OpusSerialNumber(@Interleaved));
  try

   // The channels interleaved a piece at a time
   SetLength(Interleaved,ChunkFrames*aAudio.Channels);
   Position:=0;
   while Position<aAudio.Frames do begin
    if (aAudio.Frames-Position)<ChunkFrames then begin
     Count:=TPasLLMInt32(aAudio.Frames-Position);
    end else begin
     Count:=ChunkFrames;
    end;
    for Channel:=0 to aAudio.Channels-1 do begin
     Source:=@aAudio.Samples[(Channel*aAudio.Frames)+Position];
     for Index:=0 to Count-1 do begin
      Interleaved[(Index*aAudio.Channels)+Channel]:=Source^[Index];
     end;
    end;
    Encoder.Write(@Interleaved[0],Count);
    inc(Position,Count);
   end;

   // The end of the stream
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

end.
