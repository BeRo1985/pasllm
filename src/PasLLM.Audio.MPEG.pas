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
unit PasLLM.Audio.MPEG;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// MPEG audio (ISO/IEC 11172-3 and 13818-3, Layer I, II and III of MPEG-1, MPEG-2 and MPEG-2.5, with the multichannel
// extension of 13818-3): the decoder of single frames, the stream of a whole file, and the decoding of a file into
// TPasLLMAudioSamples.
//
// The decoder of frames: one frame after the other into samples - the header read, the CRC checked, Layer I, II or III
// decoded into subband samples, and these through the polyphase synthesis of each channel. What comes out is one
// buffer of Single per channel, relative to full scale and not clipped. A frame whose CRC does not hold is taken as
// damaged: it is silent, and what the filterbanks still hold of the frames before it fades out on its own. Where the
// CRC fails in every one of the first frames checked, the encoder computed it wrongly, and it is not looked at any
// more. With Multichannel on, the multichannel extension of 13818-3 is decoded as well, where there is one: from the
// first frame whose extension is sound on, the channels are those of its presentation (Left and Right being the
// dematrixed ones then, not the downmix), with the low frequency channel and the multilingual channels beside them.
// The extension stream, where the frames need one, is given whole with SetExtensionStream. In Layer I three frames
// make one of the extension; with it on, the samples come with the third of them.
//
// The stream: in front there may be tags of ID3 version 2 (2.2, 2.3 and 2.4, with unsynchronization, extended header
// and footer), or the file is a RIFF/WAVE container whose format is MPEG (0x0050 for Layer I and II, 0x0055 for Layer
// III). At the end there may be tags of ID3 version 1, Lyrics3 and APEv2, which are left out. The title, tempo and
// key are read from the tags (TIT2, TBPM, TKEY, the title of ID3v1 where there is no other), and iTunSMPB from a
// comment or a user text. The frames are found by their sync words, a header counting only where the frames after it
// follow on. The first frame of Layer III may be no audio but a header of Xing (also called Info) with the LAME tag,
// or one of VBRI; it tells the number of frames and, with the LAME tag, how many samples the encoder put in front and
// behind. With these (or iTunSMPB) the stream is gapless: the delay of the decoder (529 samples) and of the encoder
// skipped at the beginning, the padding at the end left out. The samples come all at once, in parts of one sampling
// frequency each (a file of files glued together may change it), or from any sample on: a jump goes back far enough
// for the bit reservoir and the filterbanks to be filled, so that the samples are the same as when the stream is
// decoded from its beginning.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.MPEG.Common,
     PasLLM.Audio.MPEG.Layer12,
     PasLLM.Audio.MPEG.Layer3,
     PasLLM.Audio.MPEG.Multichannel;

const // After how many frames with a CRC, every one of them wrong, the CRC counts as the encoder's mistake
      PasLLMAudioMPEGWrongCRCFrames=4;

      // Room for the bits of an extension in one piece: three frames of Layer I and a frame of the extension stream
      PasLLMAudioMPEGExtensionBufferBytes=8192;

      // How many frames must follow each other for a sync word to count as one
      PasLLMAudioMPEGStreamConfirmFrames=3;

      // The delay of a decoder of Layer III: the first sample of the input comes out 529 samples late (528 of the
      // filterbanks and one more by the convention of the LAME tag)
      PasLLMAudioMPEGLayer3DecoderDelay=529;

      // How far into a file a stream is looked for
      PasLLMAudioMPEGStreamSearchBytes=1 shl 20;

type TPasLLMAudioMPEGLayer1Frame=record
      Data:array[0..2047] of TPasLLMUInt8;
      Bytes:TPasLLMInt32;
      AudioEnd:TPasLLMSizeInt;
     end;
     PPasLLMAudioMPEGLayer1Frame=^TPasLLMAudioMPEGLayer1Frame;

     { TPasLLMAudioMPEGDecoder }

     TPasLLMAudioMPEGDecoder=class
      private
       fLayer3:TPasLLMAudioMPEGLayer3Decoder;
       fMultichannel:TPasLLMAudioMPEGMultichannelLayer12;
       fMultichannel3:TPasLLMAudioMPEGMultichannelLayer3;
       // The one of both that decoded the extension last
       fActiveMultichannel:TPasLLMAudioMPEGMultichannelDecoder;
       fSynthesis:array[0..PasLLMAudioMPEGMultichannelOutputs-1] of TPasLLMAudioMPEGSynthesis;
       fMultilingualSynthesis:array[0..PasLLMAudioMPEGMultilingualChannels-1] of TPasLLMAudioMPEGSynthesis;
       fSlots:array[0..1] of TPasLLMAudioMPEGSubbandSlots;
       fNormalized:array[0..1] of TPasLLMAudioMPEGSubbandSlots;
       fAllocation:TPasLLMAudioMPEGLayer12Allocation;
       fFrameAllocation:TPasLLMAudioMPEGLayer12Allocation;
       fOutput:array[0..PasLLMAudioMPEGMultichannelOutputs-1,0..PasLLMAudioMPEGMaximumFrameSamples-1] of TPasLLMFloat;
       fMultilingualOutput:array[0..PasLLMAudioMPEGMultilingualChannels-1,0..PasLLMAudioMPEGMaximumFrameSamples-1] of TPasLLMFloat;
       fLFEOutput:array[0..PasLLMAudioMPEGLFESamples-1] of TPasLLMFloat;
       fRoles:array[0..PasLLMAudioMPEGMultichannelOutputs-1] of TPasLLMAudioMPEGMultichannelOutput;
       fHeader:TPasLLMAudioMPEGHeader;
       fChannels:TPasLLMInt32;
       fSamples:TPasLLMInt32;
       fSampleRate:TPasLLMInt32;
       fMultilingualChannels:TPasLLMInt32;
       fMultilingualSamples:TPasLLMInt32;
       fLFE:boolean;
       fDamaged:boolean;
       fCRCFrames:TPasLLMInt32;
       fCRCGood:TPasLLMInt32;
       fCRCFailures:TPasLLMInt32;
       fIgnoreCRC:boolean;
       fMultichannelEnabled:boolean;
       fMultichannelDetected:boolean;
       fExtensionBits:array[0..PasLLMAudioMPEGExtensionBufferBytes-1] of TPasLLMUInt8;
       fExtensionStream:PPasLLMUInt8Array;
       fExtensionStreamBytes:TPasLLMSizeInt;
       fExtensionPosition:TPasLLMSizeInt;
       fLayer1Frames:array[0..2] of TPasLLMAudioMPEGLayer1Frame;
       fLayer1Count:TPasLLMInt32;
       fLayer1Locked:boolean;
       fLayer1Skip:TPasLLMInt32;
       fLayer1Tries:TPasLLMInt32;
       function GetOutput(const aChannel:TPasLLMInt32):PPasLLMFloat;
       function GetRole(const aChannel:TPasLLMInt32):TPasLLMAudioMPEGMultichannelOutput;
       function GetMultilingualOutput(const aChannel:TPasLLMInt32):PPasLLMFloat;
       function GetLFEOutput:PPasLLMFloat;
       function GetMultichannelHeader:TPasLLMAudioMPEGMultichannelHeader;
       function CheckCRC(const aData:PPasLLMUInt8Array;const aProtectedEnd:TPasLLMSizeInt):boolean;
       function TakeExtensionFrame(const aTarget:TPasLLMSizeInt):TPasLLMSizeInt;
       procedure Synthesize(const aStereoSlots:TPasLLMInt32);
       function DecodeMultichannel(const aBits:TPasLLMSizeInt):boolean;
       function DecodeLayer1Triple(const aData:PPasLLMUInt8Array;const aBytes:TPasLLMInt32):boolean;
       procedure DecodeLayer3Multichannel(const aNext:PPasLLMUInt8Array;const aNextBytes:TPasLLMInt32);
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       // Forgets what the filterbanks and the bit reservoir hold: after a jump in the stream
       procedure Reset;
       // The extension stream belonging to the frames, kept as it is given, nil for none
       procedure SetExtensionStream(const aData:TPasLLMPointer;const aBytes:TPasLLMSizeInt);
       // The frame of aBytes at aData, with its header; aBytes from its header to the next. False where it is no frame
       // that can be read; else Samples samples of Channels channels in Output, silent where the frame is damaged or
       // (Layer III, the first frames after a jump) its main data is not there yet. The extension of Layer III ends
       // where the main data of the next frame begins: aNext, where given, is that frame, of aNextBytes
       function DecodeFrame(const aData:TPasLLMPointer;const aBytes:TPasLLMInt32):boolean; overload;
       function DecodeFrame(const aData:TPasLLMPointer;const aBytes:TPasLLMInt32;const aNext:TPasLLMPointer;const aNextBytes:TPasLLMInt32):boolean; overload;
      public
       property Header:TPasLLMAudioMPEGHeader read fHeader;
       property Channels:TPasLLMInt32 read fChannels;
       property Samples:TPasLLMInt32 read fSamples;
       property SampleRate:TPasLLMInt32 read fSampleRate;
       property Output[const aChannel:TPasLLMInt32]:PPasLLMFloat read GetOutput;
       // Which channel of the presentation each channel is; Left and Right for stereo, Left for mono
       property Roles[const aChannel:TPasLLMInt32]:TPasLLMAudioMPEGMultichannelOutput read GetRole;
       // The multilingual channels of the extension, at the sampling frequency or half of it
       property MultilingualChannels:TPasLLMInt32 read fMultilingualChannels;
       property MultilingualSamples:TPasLLMInt32 read fMultilingualSamples;
       property MultilingualOutput[const aChannel:TPasLLMInt32]:PPasLLMFloat read GetMultilingualOutput;
       // The low frequency channel of the extension: 12 samples a frame at 1/96 of the sampling frequency
       property LFE:boolean read fLFE;
       property LFEOutput:PPasLLMFloat read GetLFEOutput;
       // Whether the multichannel extension is decoded, and whether one has been found; its header that was last sound
       property Multichannel:boolean read fMultichannelEnabled write fMultichannelEnabled;
       property MultichannelDetected:boolean read fMultichannelDetected;
       property MultichannelHeader:TPasLLMAudioMPEGMultichannelHeader read GetMultichannelHeader;
       // Where in the extension stream the next of its frames is read
       property ExtensionPosition:TPasLLMSizeInt read fExtensionPosition write fExtensionPosition;
       // Whether the last frame was silent for want of data: damaged, or its main data not there yet
       property Damaged:boolean read fDamaged;
       property CRCFailures:TPasLLMInt32 read fCRCFailures;
     end;

     // The channels of a stream, in the order of WAV
     TPasLLMAudioMPEGStreamRole=
      (
       Left,
       Right,
       Center,
       LFE,
       LeftSurround,
       RightSurround,
       Surround,
       Left2,
       Right2,
       Multilingual
      );

     // Samples relative to full scale
     TPasLLMAudioMPEGValues=array of TPasLLMDouble;

     TPasLLMAudioMPEGStreamChannel=record
      Role:TPasLLMAudioMPEGStreamRole;
      // Which multilingual channel, from 0
      Index:TPasLLMInt32;
      // Its rate is that of the part divided by this: 1, 2 for multilingual channels at half rate, 96 for the low
      // frequency channel
      Factor:TPasLLMInt32;
      // Its own, rounded down where Factor does not divide that of the part
      SampleRate:TPasLLMInt32;
      Samples:TPasLLMAudioMPEGValues;
     end;
     PPasLLMAudioMPEGStreamChannel=^TPasLLMAudioMPEGStreamChannel;

     TPasLLMAudioMPEGStreamChannels=array of TPasLLMAudioMPEGStreamChannel;

     // A part of the stream with one sampling frequency and one set of channels
     TPasLLMAudioMPEGStreamSegment=record
      SampleRate:TPasLLMInt32;
      // In samples at SampleRate
      Length:TPasLLMInt64;
      Channels:TPasLLMAudioMPEGStreamChannels;
     end;
     PPasLLMAudioMPEGStreamSegment=^TPasLLMAudioMPEGStreamSegment;

     TPasLLMAudioMPEGStreamSegments=array of TPasLLMAudioMPEGStreamSegment;

     TPasLLMAudioMPEGStreamFrame=record
      Position:TPasLLMInt64;
      Bytes:TPasLLMInt32;
      // Where its samples begin in the decoded stream, before gapless trimming
      Sample:TPasLLMInt64;
      Header:TPasLLMAudioMPEGHeader;
     end;
     PPasLLMAudioMPEGStreamFrame=^TPasLLMAudioMPEGStreamFrame;

     TPasLLMAudioMPEGStreamFrames=array of TPasLLMAudioMPEGStreamFrame;

     { TPasLLMAudioMPEGStream }

     TPasLLMAudioMPEGStream=class
      private
       fData:TPasLLMUInt8DynamicArray;
       fExtension:TPasLLMUInt8DynamicArray;
       fAudioStart:TPasLLMInt64;
       fAudioEnd:TPasLLMInt64;
       fFrames:TPasLLMAudioMPEGStreamFrames;
       fFrameCount:TPasLLMInt32;
       fFirstFrame:TPasLLMInt32;
       fFreeFormatBytes:TPasLLMInt32;
       fHeader:TPasLLMAudioMPEGHeader;
       fSampleRate:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fTitle:TPasLLMUTF8String;
       fKey:TPasLLMUTF8String;
       fTempo:TPasLLMDouble;
       fEncoderDelay:TPasLLMInt32;
       fEncoderPadding:TPasLLMInt32;
       fGapless:boolean;
       fGaplessLength:TPasLLMInt64;
       fXingFrames:TPasLLMInt64;
       fStartSkip:TPasLLMInt64;
       fLength:TPasLLMInt64;
       fWaveLength:TPasLLMInt64;
       fMultichannelProbed:boolean;
       fMultichannel:boolean;
       fMultichannelHeader:TPasLLMAudioMPEGMultichannelHeader;
       fDecoder:TPasLLMAudioMPEGDecoder;
       fReadFrame:TPasLLMInt32;
       fReadPosition:TPasLLMInt64;
       fReadBuffer:array[0..1,0..PasLLMAudioMPEGMaximumFrameSamples-1] of TPasLLMFloat;
       fReadBufferStart:TPasLLMInt64;
       fReadBufferSamples:TPasLLMInt32;
       function FrameAt(const aPosition:TPasLLMInt64;out aHeader:TPasLLMAudioMPEGHeader;out aBytes:TPasLLMInt32):boolean;
       function FreeFormatLength(const aPosition:TPasLLMInt64;const aHeader:TPasLLMAudioMPEGHeader):TPasLLMInt32;
       function Confirmed(const aPosition:TPasLLMInt64):boolean;
       procedure ReadID3v2(const aPosition:TPasLLMInt64;out aEnd:TPasLLMInt64);
       procedure ReadID3v2Frames(const aTag:TPasLLMUInt8DynamicArray;const aVersion:TPasLLMInt32);
       procedure ReadEndTags;
       procedure ReadRIFF;
       procedure ScanFrames;
       procedure ReadXing;
       function DecodeFrameAt(const aDecoder:TPasLLMAudioMPEGDecoder;const aFrame:TPasLLMInt32):boolean;
       function PrerollFrame(const aFrame:TPasLLMInt32):TPasLLMInt32;
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       // Whether aData looks like MPEG audio: an ID3v2 tag, a RIFF/WAVE container with MPEG, or confirmed frames
       class function Detect(const aData:TPasLLMPointer;const aBytes:TPasLLMInt64):boolean; static;
       // The file in aData, kept; aExtension its extension stream of 13818-3, where there is one. False where there
       // are no frames
       function Open(const aData:TPasLLMUInt8DynamicArray;const aExtension:TPasLLMUInt8DynamicArray=nil):boolean;
       // Whether the stream has the multichannel extension, by decoding its first frames; its header then in
       // MultichannelHeader
       function ProbeMultichannel:boolean;
       // The whole stream, gapless where it can be. With aMultichannel the channels of the extension where it has one,
       // else those of the frames (the compatible stereo of an extension). With aFullRate every channel at the rate of
       // its part, those of a lower one interpolated
       function Decode(const aMultichannel:boolean;out aSegments:TPasLLMAudioMPEGStreamSegments;const aFullRate:boolean=false):boolean;
       // From sample aSample of the stream on, gapless; Read gives the channels of the first frame (the compatible
       // stereo of an extension), as many as aCount samples, fewer at the end
       procedure Seek(const aSample:TPasLLMInt64);
       function Read(const aBuffers:array of PPasLLMFloat;const aCount:TPasLLMInt32):TPasLLMInt32;
      public
       property Header:TPasLLMAudioMPEGHeader read fHeader;
       property SampleRate:TPasLLMInt32 read fSampleRate;
       property Channels:TPasLLMInt32 read fChannels;
       // In samples, gapless where it can be; that of the first part where the sampling frequency changes
       property Length:TPasLLMInt64 read fLength;
       property Frames:TPasLLMAudioMPEGStreamFrames read fFrames;
       property FrameCount:TPasLLMInt32 read fFrameCount;
       property FirstFrame:TPasLLMInt32 read fFirstFrame;
       property Title:TPasLLMUTF8String read fTitle;
       property Key:TPasLLMUTF8String read fKey;
       // In beats per minute, 0 where the tags do not say
       property Tempo:TPasLLMDouble read fTempo;
       property Gapless:boolean read fGapless;
       property EncoderDelay:TPasLLMInt32 read fEncoderDelay;
       property EncoderPadding:TPasLLMInt32 read fEncoderPadding;
       property StartSkip:TPasLLMInt64 read fStartSkip;
       property Multichannel:boolean read fMultichannel;
       property MultichannelHeader:TPasLLMAudioMPEGMultichannelHeader read fMultichannelHeader;
     end;

// Whether aData begins like MPEG audio, a cheap check by the content as MPEG audio has no magic number: an ID3v2 tag,
// a RIFF/WAVE container whose format is MPEG, or three frames following each other from within the first 64 KiB on
// (two where the data ends behind the second, except in the free format)
function PasLLMIsMPEGAudio(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;

// Decodes an MPEG audio stream (Layer I to III, MPEG-1/2/2.5, ID3 and APE tags skipped, gapless trimming from the
// Xing/LAME tag, VBRI or iTunSMPB where present, the multichannel extension of 13818-3 where the stream has one) into
// channel-major floats relative to full scale, not clipped. Where the sampling frequency changes within the file, the
// part with the first one. False for anything that is not decodable MPEG audio
function PasLLMDecodeMPEG(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;

implementation

const // How far into a file PasLLMIsMPEGAudio looks for its first frame
      PasLLMAudioMPEGDetectBytes=65536;

      // Where the series of the Bessel function stops, relative to its sum, and how near a tap of the interpolation
      // has to be to a sample to be that sample
      BesselPrecision:TPasLLMDouble=1e-17;
      InterpolationEpsilon:TPasLLMDouble=1e-12;

{ TPasLLMAudioMPEGDecoder }

constructor TPasLLMAudioMPEGDecoder.Create;
begin
 inherited Create;
 fLayer3:=TPasLLMAudioMPEGLayer3Decoder.Create;
 fMultichannel:=TPasLLMAudioMPEGMultichannelLayer12.Create;
 fMultichannel3:=TPasLLMAudioMPEGMultichannelLayer3.Create;
 fActiveMultichannel:=fMultichannel;
 fMultichannelEnabled:=false;
 fMultichannelDetected:=false;
 fExtensionStream:=nil;
 fExtensionStreamBytes:=0;
 fExtensionPosition:=0;
 Reset;
 fCRCFrames:=0;
 fCRCGood:=0;
 fCRCFailures:=0;
 fIgnoreCRC:=false;
end;

destructor TPasLLMAudioMPEGDecoder.Destroy;
begin
 FreeAndNil(fMultichannel3);
 FreeAndNil(fMultichannel);
 FreeAndNil(fLayer3);
 inherited Destroy;
end;

procedure TPasLLMAudioMPEGDecoder.Reset;
var Channel:TPasLLMInt32;
begin
 fLayer3.Reset;
 fMultichannel.Reset;
 fMultichannel3.Reset;
 for Channel:=0 to PasLLMAudioMPEGMultichannelOutputs-1 do begin
  fSynthesis[Channel].Reset;
  fRoles[Channel]:=TPasLLMAudioMPEGMultichannelOutput(Channel);
 end;
 for Channel:=0 to PasLLMAudioMPEGMultilingualChannels-1 do begin
  fMultilingualSynthesis[Channel].Reset;
 end;
 FillChar(fHeader,SizeOf(fHeader),#0);
 FillChar(fLFEOutput,SizeOf(fLFEOutput),#0);
 fChannels:=0;
 fSamples:=0;
 fSampleRate:=0;
 fMultilingualChannels:=0;
 fMultilingualSamples:=0;
 fLFE:=false;
 fDamaged:=false;
 fLayer1Count:=0;
 fLayer1Locked:=false;
 fLayer1Skip:=0;
 fLayer1Tries:=0;
end;

procedure TPasLLMAudioMPEGDecoder.SetExtensionStream(const aData:TPasLLMPointer;const aBytes:TPasLLMSizeInt);
begin
 fExtensionStream:=aData;
 fExtensionStreamBytes:=aBytes;
 fExtensionPosition:=0;
end;

function TPasLLMAudioMPEGDecoder.GetOutput(const aChannel:TPasLLMInt32):PPasLLMFloat;
begin
 result:=@fOutput[aChannel,0];
end;

function TPasLLMAudioMPEGDecoder.GetRole(const aChannel:TPasLLMInt32):TPasLLMAudioMPEGMultichannelOutput;
begin
 result:=fRoles[aChannel];
end;

function TPasLLMAudioMPEGDecoder.GetMultilingualOutput(const aChannel:TPasLLMInt32):PPasLLMFloat;
begin
 result:=@fMultilingualOutput[aChannel,0];
end;

function TPasLLMAudioMPEGDecoder.GetLFEOutput:PPasLLMFloat;
begin
 result:=@fLFEOutput[0];
end;

function TPasLLMAudioMPEGDecoder.GetMultichannelHeader:TPasLLMAudioMPEGMultichannelHeader;
begin
 result:=fActiveMultichannel.Header;
end;

// The next frame of the extension stream: its sync word (12 bits 0x7ff) found, its data behind the header of 40 bits
// (sync, CRC, length in bytes, ID) put into the bits of the extension from bit aTarget on. A frame may be its header
// alone, where a frame of variable bit rate needs no more. The bits it gave, 0 where there is none
function TPasLLMAudioMPEGDecoder.TakeExtensionFrame(const aTarget:TPasLLMSizeInt):TPasLLMSizeInt;
var Position:TPasLLMSizeInt;
    Bytes:TPasLLMInt32;
begin
 result:=0;
 if not assigned(fExtensionStream) then begin
  exit;
 end;
 Position:=fExtensionPosition;
 while (Position+5)<=fExtensionStreamBytes do begin
  if (fExtensionStream^[Position]=$7f) and ((fExtensionStream^[Position+1] and $f0)=$f0) then begin
   Bytes:=((TPasLLMInt32(fExtensionStream^[Position+3]) and $0f) shl 7) or (fExtensionStream^[Position+4] shr 1);
   if Bytes>=5 then begin
    Bytes:=Min(Bytes,fExtensionStreamBytes-Position);
    result:=Min((Bytes-5)*8,(PasLLMAudioMPEGExtensionBufferBytes*8)-aTarget);
    if result>0 then begin
     PasLLMAudioMPEGCopyBits(@fExtensionStream^[Position+5],0,@fExtensionBits[0],aTarget,result);
    end else begin
     result:=0;
    end;
    fExtensionPosition:=Position+Bytes;
    exit;
   end;
  end;
  inc(Position);
 end;
 fExtensionPosition:=fExtensionStreamBytes;
end;

// The extension of aBits in fExtensionBits read with Lo and Ro of the frame, and the frame's channels set to those of
// its presentation; false where it is not sound
function TPasLLMAudioMPEGDecoder.DecodeMultichannel(const aBits:TPasLLMSizeInt):boolean;
var Reader:TPasLLMAudioMPEGBitReader;
begin
 Reader.Initialize(@fExtensionBits[0],(aBits+7) shr 3);
 Reader.Limit:=aBits;
 fActiveMultichannel:=fMultichannel;
 result:=fMultichannel.Decode(fHeader,Reader,@fSlots[0],@fSlots[1],@fNormalized[0],@fNormalized[1],@fAllocation);
 if result then begin
  fMultichannelDetected:=true;
 end else begin
  fMultichannel.Silence;
 end;
end;

// The extension of Layer III behind the audio data of Lo and Ro in the main data of the frame, up to where the main
// data of the next frame begins (aNext, else the end of this one) less the ancillary bytes, and on in the extension
// stream; its first bit stays where it lies in its byte, so that byte alignment holds
procedure TPasLLMAudioMPEGDecoder.DecodeLayer3Multichannel(const aNext:PPasLLMUInt8Array;const aNextBytes:TPasLLMInt32);
var MainData:PPasLLMUInt8Array;
    Reader:TPasLLMAudioMPEGBitReader;
    Next:TPasLLMAudioMPEGHeader;
    Start,Ends,Bits:TPasLLMSizeInt;
    NextMainDataBegin,AncillaryBits:TPasLLMInt32;
    Extension:boolean;
begin
 fActiveMultichannel:=fMultichannel3;

 // Where the main data of the next frame begins
 NextMainDataBegin:=0;
 if assigned(aNext) and (aNextBytes>=6) then begin
  Next:=TPasLLMAudioMPEGHeader.FromData(aNext);
  if ((Next.Valid and (Next.Layer=3)) and Next.IsMPEG1) and fHeader.Matches(Next) then begin
   Reader.Initialize(aNext,aNextBytes);
   Reader.Skip(32);
   if Next.HasCRC then begin
    Reader.Skip(16);
   end;
   NextMainDataBegin:=Reader.Read(9);
  end;
 end;

 // The bits of the extension in this frame, and those of its frame in the extension stream
 MainData:=fLayer3.MainData;
 Start:=fLayer3.AudioEnd;
 Reader.Initialize(MainData,fLayer3.MainDataBytes);
 Reader.Position:=Start;
 Extension:=Reader.ReadBit;
 AncillaryBits:=Reader.Read(8)*8;
 Ends:=((fLayer3.MainDataBytes-NextMainDataBegin)*8)-AncillaryBits;
 Ends:=Min(Ends,(Start+(PasLLMAudioMPEGExtensionBufferBytes*8))-8);
 Bits:=0;
 if Ends>Start then begin
  PasLLMAudioMPEGCopyBits(MainData,Start,@fExtensionBits[0],Start and 7,Ends-Start);
  Bits:=Ends-Start;
 end;
 if Extension then begin
  inc(Bits,TakeExtensionFrame((Start and 7)+Bits));
 end;
 if fDamaged or not fMultichannel3.Decode(fHeader,@fExtensionBits[0],Start and 7,Bits,fLayer3) then begin
  fMultichannel3.Silence;
 end else begin
  fMultichannelDetected:=true;
 end;
end;

// The synthesis of the channels of the frame: with an extension found those of its presentation (silent where this
// frame has no sound one), its multilingual and its low frequency channel; else the aStereoSlots slots of the channels
// of the frame itself
procedure TPasLLMAudioMPEGDecoder.Synthesize(const aStereoSlots:TPasLLMInt32);
var Channel,Slot,Index:TPasLLMInt32;
    Output:TPasLLMAudioMPEGMultichannelOutput;
    MultichannelHeader:TPasLLMAudioMPEGMultichannelHeader;
begin
 if fMultichannelEnabled and fMultichannelDetected then begin

  // The channels of the presentation, in their order
  MultichannelHeader:=fActiveMultichannel.Header;
  fChannels:=0;
  for Output:=low(TPasLLMAudioMPEGMultichannelOutput) to high(TPasLLMAudioMPEGMultichannelOutput) do begin
   if MultichannelHeader.Present(Output) then begin
    fRoles[fChannels]:=Output;
    for Slot:=0 to 35 do begin
     fSynthesis[fChannels].Process(@fActiveMultichannel.Outputs[Output]^[Slot,0],@fOutput[fChannels,Slot*PasLLMAudioMPEGSubbands]);
    end;
    inc(fChannels);
   end;
  end;
  fSamples:=36*PasLLMAudioMPEGSubbands;

  // The multilingual channels at their own sampling frequency
  fMultilingualChannels:=MultichannelHeader.MultilingualChannels;
  fMultilingualSamples:=fActiveMultichannel.MultilingualSlots*PasLLMAudioMPEGSubbands;
  for Channel:=0 to fMultilingualChannels-1 do begin
   for Slot:=0 to fActiveMultichannel.MultilingualSlots-1 do begin
    fMultilingualSynthesis[Channel].Process(@fActiveMultichannel.Multilingual[Channel]^[Slot,0],@fMultilingualOutput[Channel,Slot*PasLLMAudioMPEGSubbands]);
   end;
  end;

  // The low frequency channel as it is
  fLFE:=MultichannelHeader.LFE;
  for Index:=0 to PasLLMAudioMPEGLFESamples-1 do begin
   fLFEOutput[Index]:=fActiveMultichannel.LFE^[Index];
  end;

 end else begin

  // The channels of the frame
  fChannels:=fHeader.Channels;
  for Channel:=0 to fChannels-1 do begin
   fRoles[Channel]:=TPasLLMAudioMPEGMultichannelOutput(Channel);
   for Slot:=0 to aStereoSlots-1 do begin
    fSynthesis[Channel].Process(@fSlots[Channel][Slot,0],@fOutput[Channel,Slot*PasLLMAudioMPEGSubbands]);
   end;
  end;
  fSamples:=aStereoSlots*PasLLMAudioMPEGSubbands;
  fMultilingualChannels:=0;
  fMultilingualSamples:=0;
  fLFE:=false;

 end;
end;

// The CRC over bits 16 to 31 of the header and the protected bits behind the CRC word, against that word. Where it is
// wrong in every one of the first frames, it is the encoder's, and ignored from then on
function TPasLLMAudioMPEGDecoder.CheckCRC(const aData:PPasLLMUInt8Array;const aProtectedEnd:TPasLLMSizeInt):boolean;
var CRC:TPasLLMUInt32;
begin
 result:=true;
 if fIgnoreCRC or not fHeader.HasCRC then begin
  exit;
 end;
 CRC:=PasLLMAudioMPEGCRC($ffff,aData,16,16);
 CRC:=PasLLMAudioMPEGCRC(CRC,aData,48,aProtectedEnd-48);
 inc(fCRCFrames);
 if CRC=((TPasLLMUInt32(aData^[4]) shl 8) or aData^[5]) then begin
  inc(fCRCGood);
 end else begin
  inc(fCRCFailures);
  if (fCRCGood=0) and (fCRCFrames>=PasLLMAudioMPEGWrongCRCFrames) then begin
   fIgnoreCRC:=true;
  end else begin
   result:=false;
  end;
 end;
end;

// A frame of Layer I with the extension on: three of them make one of the extension, whose bits begin behind the
// audio data of each and end before the last bit of the first two (a continuation bit) and before the ancillary bytes
// of the third. Their samples come with the third frame. As long as no extension has been found, a group of three
// without one moves the next group on by a frame, which comes alone; after three tries the groups lie where the
// extension has them, if there is one, else the frames come one by one from then on
function TPasLLMAudioMPEGDecoder.DecodeLayer1Triple(const aData:PPasLLMUInt8Array;const aBytes:TPasLLMInt32):boolean;
var Reader,HeaderReader:TPasLLMAudioMPEGBitReader;
    Slots,Normalized:array[0..1] of PPasLLMAudioMPEGSubbandSlots;
    ProtectedEnd,Bits,Ends:TPasLLMSizeInt;
    Index,Channel,Subband,AncillaryBits:TPasLLMInt32;
    Good,Sound,Alone,Extension:boolean;
begin
 result:=false;
 if aBytes>length(fLayer1Frames[0].Data) then begin
  exit;
 end;

 // A frame alone: to move the groups on, or where there is no extension at all
 Alone:=(fLayer1Count=0) and ((fLayer1Skip>0) or ((fLayer1Tries>=3) and not fLayer1Locked));
 if Alone then begin
  if fLayer1Skip>0 then begin
   dec(fLayer1Skip);
  end;
  Reader.Initialize(aData,aBytes);
  Reader.Skip(32);
  if fHeader.HasCRC then begin
   Reader.Skip(16);
  end;
  for Channel:=0 to 1 do begin
   Slots[Channel]:=@fSlots[Channel];
   Normalized[Channel]:=@fNormalized[Channel];
  end;
  Good:=PasLLMAudioMPEGLayer1Decode(fHeader,Reader,Slots,Normalized,@fAllocation,ProtectedEnd);
  if Good then begin
   Good:=CheckCRC(aData,ProtectedEnd);
  end;
  fDamaged:=not Good;
  if fDamaged then begin
   FillChar(fSlots,SizeOf(fSlots),#0);
  end;
  Synthesize(12);
  result:=true;
  exit;
 end;

 // The frame into its place in the group: its samples into its third of the slots, its bytes kept
 Index:=fLayer1Count;
 if Index=0 then begin
  FillChar(fAllocation,SizeOf(fAllocation),#0);
  fDamaged:=false;
 end;
 Move(aData^[0],fLayer1Frames[Index].Data[0],aBytes);
 fLayer1Frames[Index].Bytes:=aBytes;
 for Channel:=0 to 1 do begin
  Slots[Channel]:=@fSlots[Channel][Index*12,0];
  Normalized[Channel]:=@fNormalized[Channel][Index*12,0];
 end;
 Reader.Initialize(aData,aBytes);
 Reader.Skip(32);
 if fHeader.HasCRC then begin
  Reader.Skip(16);
 end;
 Good:=PasLLMAudioMPEGLayer1Decode(fHeader,Reader,Slots,Normalized,@fFrameAllocation,ProtectedEnd);
 if Good then begin
  Good:=CheckCRC(aData,ProtectedEnd);
 end;
 if not Good then begin
  fDamaged:=true;
  for Channel:=0 to 1 do begin
   FillChar(Slots[Channel]^,12*SizeOf(Slots[Channel]^[0]),#0);
   FillChar(Normalized[Channel]^,12*SizeOf(Normalized[Channel]^[0]),#0);
  end;
 end;
 for Channel:=0 to 1 do begin
  for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
   fAllocation[Channel,Subband]:=fAllocation[Channel,Subband] or fFrameAllocation[Channel,Subband];
  end;
 end;
 fLayer1Frames[Index].AudioEnd:=Reader.Position;
 inc(fLayer1Count);
 fSamples:=0;
 result:=true;
 if fLayer1Count<3 then begin
  exit;
 end;
 fLayer1Count:=0;

 // The bits of the extension out of the three frames, then those of the extension stream: whether it has one, and
 // the ancillary bytes at the end of the third frame, are at its very beginning. Each part ends a bit before its frame
 // (or the ancillary bytes), as the conformance streams of 13818-4 are made
 Bits:=0;
 HeaderReader.Initialize(@fLayer1Frames[0].Data[0],fLayer1Frames[0].Bytes);
 HeaderReader.Skip(fLayer1Frames[0].AudioEnd);
 AncillaryBits:=0;
 Extension:=HeaderReader.ReadBit;
 if Extension then begin
  AncillaryBits:=HeaderReader.Read(8)*8;
 end;
 for Index:=0 to 2 do begin
  Ends:=(fLayer1Frames[Index].Bytes*8)-1;
  if Index=2 then begin
   dec(Ends,AncillaryBits);
  end;
  Ends:=Min(Ends-fLayer1Frames[Index].AudioEnd,(PasLLMAudioMPEGExtensionBufferBytes*8)-Bits);
  if Ends>0 then begin
   PasLLMAudioMPEGCopyBits(@fLayer1Frames[Index].Data[0],fLayer1Frames[Index].AudioEnd,@fExtensionBits[0],Bits,Ends);
   inc(Bits,Ends);
  end;
 end;
 if Extension then begin
  inc(Bits,TakeExtensionFrame(Bits));
 end;
 Sound:=(not fDamaged) and DecodeMultichannel(Bits);

 // Without an extension so far, the next group begins a frame later
 if Sound then begin
  fLayer1Locked:=true;
 end else if not fLayer1Locked then begin
  inc(fLayer1Tries);
  if fLayer1Tries<3 then begin
   fLayer1Skip:=1;
  end;
 end;

 Synthesize(36);
end;

function TPasLLMAudioMPEGDecoder.DecodeFrame(const aData:TPasLLMPointer;const aBytes:TPasLLMInt32):boolean;
begin
 result:=DecodeFrame(aData,aBytes,nil,0);
end;

function TPasLLMAudioMPEGDecoder.DecodeFrame(const aData:TPasLLMPointer;const aBytes:TPasLLMInt32;const aNext:TPasLLMPointer;const aNextBytes:TPasLLMInt32):boolean;
var Data:PPasLLMUInt8Array;
    Reader:TPasLLMAudioMPEGBitReader;
    Slots,Normalized:array[0..1] of PPasLLMAudioMPEGSubbandSlots;
    ProtectedEnd,Start,Ends,Bits:TPasLLMSizeInt;
    Channel,SlotCount,AncillaryBits:TPasLLMInt32;
    Good,Extension:boolean;
begin
 result:=false;
 Data:=aData;
 if aBytes<4 then begin
  exit;
 end;
 fHeader:=TPasLLMAudioMPEGHeader.FromData(aData);
 if not fHeader.Valid then begin
  exit;
 end;
 fSampleRate:=fHeader.SampleRate;
 for Channel:=0 to 1 do begin
  Slots[Channel]:=@fSlots[Channel];
  Normalized[Channel]:=@fNormalized[Channel];
 end;

 // Behind the header, and the CRC where there is one
 Reader.Initialize(aData,aBytes);
 Reader.Skip(32);
 if fHeader.HasCRC then begin
  Reader.Skip(16);
 end;

 case fHeader.Layer of
  1,2:begin

   // Layer I with the extension: in groups of three frames
   if ((fHeader.Layer=1) and fMultichannelEnabled) and fHeader.IsMPEG1 then begin
    result:=DecodeLayer1Triple(Data,aBytes);
    exit;
   end;

   // Layer I and II: the subband samples, silent where the frame is short or its CRC wrong
   if fHeader.Layer=1 then begin
    Good:=PasLLMAudioMPEGLayer1Decode(fHeader,Reader,Slots,Normalized,@fAllocation,ProtectedEnd);
    SlotCount:=12;
   end else begin
    Good:=PasLLMAudioMPEGLayer2Decode(fHeader,Reader,Slots,Normalized,@fAllocation,ProtectedEnd);
    SlotCount:=36;
   end;
   if Good then begin
    Good:=CheckCRC(Data,ProtectedEnd);
   end;
   fDamaged:=not Good;
   if fDamaged then begin
    FillChar(fSlots,SizeOf(fSlots),#0);
    FillChar(fNormalized,SizeOf(fNormalized),#0);
   end;

   // The extension of Layer II behind the audio data, up to the ancillary bytes where it goes on in the extension
   // stream; its frame is taken whenever the extension says there is one, so that both streams stay together
   if (fMultichannelEnabled and (fHeader.Layer=2)) and fHeader.IsMPEG1 then begin
    Start:=Reader.Position;
    Extension:=Reader.ReadBit;
    AncillaryBits:=0;
    if Extension then begin
     AncillaryBits:=Reader.Read(8)*8;
    end;
    Ends:=Min((aBytes*8)-AncillaryBits,Start+(PasLLMAudioMPEGExtensionBufferBytes*8));
    Bits:=0;
    if Ends>Start then begin
     PasLLMAudioMPEGCopyBits(Data,Start,@fExtensionBits[0],0,Ends-Start);
     Bits:=Ends-Start;
    end;
    if Extension and (Good or fMultichannelDetected) then begin
     inc(Bits,TakeExtensionFrame(Bits));
    end;
    if Good then begin
     DecodeMultichannel(Bits);
    end else begin
     fMultichannel.Silence;
    end;
   end;

  end;
  else begin

   // Layer III: the CRC covers the side information, whose length is fixed, so it is known before the frame is
   // decoded; a damaged frame still gives its main data to the reservoir
   SlotCount:=fHeader.SamplesPerFrame div PasLLMAudioMPEGSubbands;
   Good:=(aBytes*8)>=(Reader.Position+(PasLLMAudioMPEGLayer3SideInfoBytes(fHeader)*8));
   if Good then begin
    Good:=CheckCRC(Data,Reader.Position+(PasLLMAudioMPEGLayer3SideInfoBytes(fHeader)*8));
   end;
   if not fLayer3.Decode(fHeader,Reader,not Good) then begin
    exit;
   end;
   fDamaged:=not fLayer3.Decoded;
   if fMultichannelEnabled and fHeader.IsMPEG1 then begin
    DecodeLayer3Multichannel(aNext,aNextBytes);
   end;
   for Channel:=0 to fHeader.Channels-1 do begin
    fLayer3.Synthesize(Channel,@fSlots[Channel]);
   end;

  end;
 end;

 // The synthesis of every channel, slot by slot
 Synthesize(SlotCount);

 result:=true;
end;

// Four bytes at aPosition as a big-endian number, 0 where they are not all within aData
function BigEndian32(const aData:TPasLLMUInt8DynamicArray;const aPosition:TPasLLMInt64):TPasLLMUInt32;
begin
 if (aPosition>=0) and ((aPosition+4)<=length(aData)) then begin
  result:=PasLLMAudioRead32BE(@aData[aPosition]);
 end else begin
  result:=0;
 end;
end;

// Four bytes at aPosition as a little-endian number, 0 where they are not all within aData
function LittleEndian32(const aData:TPasLLMUInt8DynamicArray;const aPosition:TPasLLMInt64):TPasLLMUInt32;
begin
 if (aPosition>=0) and ((aPosition+4)<=length(aData)) then begin
  result:=PasLLMAudioRead32LE(@aData[aPosition]);
 end else begin
  result:=0;
 end;
end;

// Four bytes at aPosition as a syncsafe number of ID3v2 (seven bits each), 0 where they are not all within aData
function SyncSafe32(const aData:TPasLLMUInt8DynamicArray;const aPosition:TPasLLMInt64):TPasLLMUInt32;
begin
 if (aPosition>=0) and ((aPosition+4)<=length(aData)) then begin
  result:=(((TPasLLMUInt32(aData[aPosition]) and $7f) shl 21) or ((TPasLLMUInt32(aData[aPosition+1]) and $7f) shl 14)) or
          (((TPasLLMUInt32(aData[aPosition+2]) and $7f) shl 7) or (TPasLLMUInt32(aData[aPosition+3]) and $7f));
 end else begin
  result:=0;
 end;
end;

// Whether the characters of aTag stand at aPosition
function Tag4(const aData:TPasLLMUInt8DynamicArray;const aPosition:TPasLLMInt64;const aTag:TPasLLMRawByteString):boolean;
var Index:TPasLLMInt32;
begin
 result:=(aPosition>=0) and ((aPosition+System.Length(aTag))<=System.Length(aData));
 if result then begin
  for Index:=1 to System.Length(aTag) do begin
   if aData[(aPosition+Index)-1]<>ord(aTag[Index]) then begin
    result:=false;
    exit;
   end;
  end;
 end;
end;

// The text without the characters up to the space at its beginning and its end, as Trim takes them away; byte by
// byte, which leaves UTF-8 as it is
function TrimText(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
var First,Last:TPasLLMInt32;
begin
 First:=1;
 Last:=System.Length(aText);
 while (First<=Last) and (aText[First]<=' ') do begin
  inc(First);
 end;
 while (Last>=First) and (aText[Last]<=' ') do begin
  dec(Last);
 end;
 result:=Copy(aText,First,(Last-First)+1);
end;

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
  if Term<(result*BesselPrecision) then begin
   break;
  end;
 end;
end;

// aSamples at an aFactor times higher rate, aLength of them, by a sinc in a Kaiser window over Taps samples on either
// side; the samples there are kept as they are, those between are interpolated
function Interpolate(const aSamples:TPasLLMAudioMPEGValues;const aFactor:TPasLLMInt32;const aLength:TPasLLMInt64):TPasLLMAudioMPEGValues;
const Taps=16;
      Beta=8.0;
var Weights:TPasLLMAudioMPEGValues;
    Phase,Tap:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Base,Source:TPasLLMInt64;
    Distance,Position,Sum:TPasLLMDouble;
begin

 // The weights of every phase, tap 0 the one Taps-1 samples before the sample at or before the position
 Weights:=nil;
 SetLength(Weights,(aFactor*Taps)*2);
 for Phase:=0 to aFactor-1 do begin
  for Tap:=0 to (Taps*2)-1 do begin
   Distance:=((Taps-1)-Tap)+(Phase/aFactor);
   if abs(Distance)<InterpolationEpsilon then begin
    Weights[((Phase*Taps)*2)+Tap]:=1.0;
   end else if abs(Distance)<Taps then begin
    Position:=Distance*pi;
    Weights[((Phase*Taps)*2)+Tap]:=(sin(Position)/Position)*(BesselI0(Beta*sqrt(1.0-sqr(Distance/Taps)))/BesselI0(Beta));
   end else begin
    Weights[((Phase*Taps)*2)+Tap]:=0.0;
   end;
  end;
 end;

 // Every sample of the higher rate from the samples around its position
 result:=nil;
 if aLength>(high(TPasLLMSizeInt) div SizeOf(TPasLLMDouble)) then begin
  raise EPasLLMAudio.Create('Interpolated MPEG samples exceed the addressable size');
 end;
 SetLength(result,aLength);
 for Index:=0 to aLength-1 do begin
  Base:=Index div aFactor;
  Phase:=Index mod aFactor;
  Sum:=0.0;
  for Tap:=0 to (Taps*2)-1 do begin
   Source:=(Base-(Taps-1))+Tap;
   if (Source>=0) and (Source<System.Length(aSamples)) then begin
    Sum:=Sum+(aSamples[Source]*Weights[((Phase*Taps)*2)+Tap]);
   end;
  end;
  result[Index]:=Sum;
 end;
end;

// Takes out the bytes 0 that unsynchronization put behind every 0xff
function Resynchronize(const aData:TPasLLMUInt8DynamicArray):TPasLLMUInt8DynamicArray;
var Source,Target:TPasLLMInt64;
begin
 result:=nil;
 SetLength(result,System.Length(aData));
 Target:=0;
 Source:=0;
 while Source<System.Length(aData) do begin
  result[Target]:=aData[Source];
  inc(Target);
  if ((aData[Source]=$ff) and ((Source+1)<System.Length(aData))) and (aData[Source+1]=0) then begin
   inc(Source);
  end;
  inc(Source);
 end;
 SetLength(result,Target);
end;

// A text of ID3: its encoding byte (0 ISO-8859-1, 1 UTF-16 with byte order mark, 2 UTF-16 big endian, 3 UTF-8) and the
// text behind it, up to the first terminator, as UTF-8. aRest is where it ends behind the terminator
function ID3Text(const aData:TPasLLMUInt8DynamicArray;const aFrom,aUntil:TPasLLMInt64;const aEncoding:TPasLLMInt32;out aRest:TPasLLMInt64):TPasLLMUTF8String;
var Position:TPasLLMInt64;
    Text:TPasLLMUTF16String;
    Unit16:TPasLLMUInt16;
    BigEndian:boolean;
    Code:TPasLLMUInt32;
    Bytes:TPasLLMUInt8DynamicArray;
    Count:TPasLLMInt32;
begin
 result:='';
 Position:=aFrom;
 aRest:=aUntil;
 case aEncoding of
  1,2:begin

   // UTF-16: with a byte order mark (1) or big endian without (2)
   BigEndian:=aEncoding=2;
   if (aEncoding=1) and ((Position+1)<aUntil) then begin
    if (aData[Position]=$fe) and (aData[Position+1]=$ff) then begin
     BigEndian:=true;
     inc(Position,2);
    end else if (aData[Position]=$ff) and (aData[Position+1]=$fe) then begin
     BigEndian:=false;
     inc(Position,2);
    end;
   end;
   Text:='';
   SetLength(Text,Max(0,(aUntil-Position) div 2));
   Count:=0;
   while (Position+1)<aUntil do begin
    if BigEndian then begin
     Unit16:=(TPasLLMUInt16(aData[Position]) shl 8) or aData[Position+1];
    end else begin
     Unit16:=(TPasLLMUInt16(aData[Position+1]) shl 8) or aData[Position];
    end;
    inc(Position,2);
    if Unit16=0 then begin
     aRest:=Position;
     break;
    end;
    inc(Count);
    Text[Count]:=WideChar(Unit16);
   end;
   SetLength(Text,Count);
   result:=UTF8Encode(Text);

  end;
  else begin

   // UTF-8 as it is (3), or ISO-8859-1 with the upper half as two bytes of UTF-8
   Bytes:=nil;
   SetLength(Bytes,Max(0,(aUntil-Position)*2));
   Count:=0;
   while (Position<aUntil) and (aData[Position]<>0) do begin
    Code:=aData[Position];
    if (aEncoding=3) or (Code<$80) then begin
     Bytes[Count]:=Code;
     inc(Count);
    end else begin
     Bytes[Count]:=$c0 or (Code shr 6);
     Bytes[Count+1]:=$80 or (Code and $3f);
     inc(Count,2);
    end;
    inc(Position);
   end;
   aRest:=Min(Position+1,aUntil);
   if Count>0 then begin
    SetLength(result,Count);
    Move(Bytes[0],result[1],Count);
   end;

  end;
 end;
end;

// Whether aData of aSize holds a RIFF/WAVE container whose format is MPEG, by its chunks within aSize
function RIFFHoldsMPEG(const aData:PPasLLMUInt8Array;const aSize:TPasLLMInt64):boolean;
var Position,ChunkEnd:TPasLLMInt64;
    Size:TPasLLMUInt32;
    FormatTag:TPasLLMInt32;
begin
 result:=false;
 if aSize<12 then begin
  exit;
 end;
 if (PasLLMAudioRead32BE(@aData^[0])<>TPasLLMUInt32($52494646)) or (PasLLMAudioRead32BE(@aData^[8])<>TPasLLMUInt32($57415645)) then begin
  exit;
 end;
 Position:=12;
 while (Position+8)<=aSize do begin
  Size:=PasLLMAudioRead32LE(@aData^[Position+4]);
  ChunkEnd:=Min((Position+8)+Size,aSize);
  if (PasLLMAudioRead32BE(@aData^[Position])=TPasLLMUInt32($666d7420)) and ((ChunkEnd-(Position+8))>=2) then begin
   FormatTag:=PasLLMAudioRead16LE(@aData^[Position+8]);
   result:=(FormatTag=$0050) or (FormatTag=$0055);
   exit;
  end;
  Position:=ChunkEnd+(Size and 1);
 end;
end;

{ TPasLLMAudioMPEGStream }

constructor TPasLLMAudioMPEGStream.Create;
begin
 inherited Create;
 fData:=nil;
 fExtension:=nil;
 fFrames:=nil;
 fFrameCount:=0;
 fDecoder:=TPasLLMAudioMPEGDecoder.Create;
end;

destructor TPasLLMAudioMPEGStream.Destroy;
begin
 FreeAndNil(fDecoder);
 fFrames:=nil;
 fData:=nil;
 fExtension:=nil;
 inherited Destroy;
end;

// The header at aPosition and the length of its frame, where it is a valid one whose length is known
function TPasLLMAudioMPEGStream.FrameAt(const aPosition:TPasLLMInt64;out aHeader:TPasLLMAudioMPEGHeader;out aBytes:TPasLLMInt32):boolean;
var FreeBytes:TPasLLMInt32;
begin
 result:=false;
 aBytes:=0;
 FillChar(aHeader,SizeOf(aHeader),#0);
 if (aPosition<0) or ((aPosition+4)>fAudioEnd) then begin
  exit;
 end;
 aHeader:=TPasLLMAudioMPEGHeader.FromData(@fData[aPosition]);
 if not aHeader.Valid then begin
  exit;
 end;
 if aHeader.FreeFormat then begin
  FreeBytes:=fFreeFormatBytes;
  if FreeBytes=0 then begin
   FreeBytes:=FreeFormatLength(aPosition,aHeader);
  end;
  aBytes:=aHeader.FrameBytes(FreeBytes);
 end else begin
  aBytes:=aHeader.FrameBytes(0);
 end;
 result:=aBytes>4;
end;

// The length of the frames of the free format without padding: the distance to the next header that matches, where
// the one after it matches as well at the same distance or the file ends there. 0 where none is found
function TPasLLMAudioMPEGStream.FreeFormatLength(const aPosition:TPasLLMInt64;const aHeader:TPasLLMAudioMPEGHeader):TPasLLMInt32;
var Distance:TPasLLMInt32;
    Next,After:TPasLLMInt64;
    NextHeader,AfterHeader:TPasLLMAudioMPEGHeader;
begin
 result:=0;
 for Distance:=4 to 16384 do begin
  Next:=aPosition+Distance;
  if (Next+4)>fAudioEnd then begin
   break;
  end;
  NextHeader:=TPasLLMAudioMPEGHeader.FromData(@fData[Next]);
  if aHeader.Matches(NextHeader) then begin
   After:=(Next+(Distance-aHeader.PaddingBytes))+NextHeader.PaddingBytes;
   if (After+4)>fAudioEnd then begin
    result:=Distance-aHeader.PaddingBytes;
    exit;
   end;
   AfterHeader:=TPasLLMAudioMPEGHeader.FromData(@fData[After]);
   if aHeader.Matches(AfterHeader) then begin
    result:=Distance-aHeader.PaddingBytes;
    exit;
   end;
  end;
 end;
end;

// Whether a frame begins at aPosition: its header valid, and the next ones following on and matching it, as many as
// there are up to the end of the audio
function TPasLLMAudioMPEGStream.Confirmed(const aPosition:TPasLLMInt64):boolean;
var Position:TPasLLMInt64;
    Header,Next:TPasLLMAudioMPEGHeader;
    Bytes,NextBytes,Count:TPasLLMInt32;
begin
 result:=FrameAt(aPosition,Header,Bytes);
 if not result then begin
  exit;
 end;
 Position:=aPosition+Bytes;
 for Count:=1 to PasLLMAudioMPEGStreamConfirmFrames-1 do begin
  if (Position+4)>fAudioEnd then begin
   exit;
  end;
  if not (FrameAt(Position,Next,NextBytes) and Header.Matches(Next)) then begin
   result:=false;
   exit;
  end;
  inc(Position,NextBytes);
 end;
end;

// A tag of ID3 version 2 at aPosition: its frames read, aEnd behind it (with its footer)
procedure TPasLLMAudioMPEGStream.ReadID3v2(const aPosition:TPasLLMInt64;out aEnd:TPasLLMInt64);
var Version,Flags:TPasLLMInt32;
    Size,Start,Skip:TPasLLMInt64;
    Tag:TPasLLMUInt8DynamicArray;
begin
 aEnd:=aPosition;
 if not (Tag4(fData,aPosition,'ID3') and ((aPosition+10)<=System.Length(fData))) then begin
  exit;
 end;
 Version:=fData[aPosition+3];
 Flags:=fData[aPosition+5];
 Size:=SyncSafe32(fData,aPosition+6);
 aEnd:=(aPosition+10)+Size;
 if (Flags and $10)<>0 then begin
  inc(aEnd,10);
 end;
 aEnd:=Min(aEnd,System.Length(fData));
 if (Version<2) or (Version>4) then begin
  exit;
 end;

 // The frames: the whole tag resynchronized where it says so (2.2 and 2.3; 2.4 marks it per frame), behind an
 // extended header
 Start:=aPosition+10;
 Tag:=Copy(fData,Start,Min(Size,System.Length(fData)-Start));
 if ((Flags and $80)<>0) and (Version<4) then begin
  Tag:=Resynchronize(Tag);
 end;
 if (((Flags and $40)<>0) and (Version>=3)) and (System.Length(Tag)>=4) then begin
  if Version=3 then begin
   Skip:=4+TPasLLMInt64(BigEndian32(Tag,0));
  end else begin
   Skip:=SyncSafe32(Tag,0);
  end;
  if Skip>=System.Length(Tag) then begin
   Tag:=nil;
  end else begin
   Tag:=Copy(Tag,Skip,System.Length(Tag)-Skip);
  end;
 end;
 ReadID3v2Frames(Tag,Version);
end;

// The frames of an ID3v2 tag: the title, the tempo, the key, and iTunSMPB from a comment or user text
procedure TPasLLMAudioMPEGStream.ReadID3v2Frames(const aTag:TPasLLMUInt8DynamicArray;const aVersion:TPasLLMInt32);
var Position,Size,FrameEnd,Rest:TPasLLMInt64;
    ID:TPasLLMRawByteString;
    FrameFlags,Encoding,IDLength,Index:TPasLLMInt32;
    Frame:TPasLLMUInt8DynamicArray;
    Text,Description,Value:TPasLLMUTF8String;
    Code:TPasLLMInt32;
    Number:TPasLLMDouble;

 // iTunSMPB: " 00000000 delay padding length ...", in hexadecimal
 procedure TakeSMPB(const aValue:TPasLLMUTF8String);
 var Parts:TPasLLMUTF8StringDynamicArray;
     Index,Count,PartStart:TPasLLMInt32;
 begin

  // The runs of hexadecimal digits, each as one part
  Parts:=nil;
  Count:=0;
  PartStart:=0;
  for Index:=1 to System.Length(aValue)+1 do begin
   if (Index<=System.Length(aValue)) and (aValue[Index] in ['0'..'9','A'..'F','a'..'f']) then begin
    if PartStart=0 then begin
     PartStart:=Index;
    end;
   end else if PartStart>0 then begin
    if System.Length(Parts)<=Count then begin
     SetLength(Parts,(Count*2)+16);
    end;
    Parts[Count]:=Copy(aValue,PartStart,Index-PartStart);
    inc(Count);
    PartStart:=0;
   end;
  end;
  SetLength(Parts,Count);

  if (Count>=4) and not fGapless then begin
   fEncoderDelay:=StrToIntDef('$'+String(Parts[1]),0);
   fEncoderPadding:=StrToIntDef('$'+String(Parts[2]),0);
   fGaplessLength:=StrToInt64Def('$'+String(Parts[3]),0);
   fGapless:=true;
  end;
 end;

begin
 Position:=0;
 ID:='';
 while true do begin

  // The frame header: 3 characters and 3 bytes of size in 2.2, 4 characters, 4 bytes (syncsafe in 2.4) and 2 bytes
  // of flags after
  if aVersion=2 then begin
   if (Position+6)>System.Length(aTag) then begin
    break;
   end;
   IDLength:=3;
   Size:=((TPasLLMInt64(aTag[Position+3]) shl 16) or (TPasLLMInt64(aTag[Position+4]) shl 8)) or aTag[Position+5];
   FrameFlags:=0;
  end else begin
   if (Position+10)>System.Length(aTag) then begin
    break;
   end;
   IDLength:=4;
   if aVersion=4 then begin
    Size:=SyncSafe32(aTag,Position+4);
   end else begin
    Size:=BigEndian32(aTag,Position+4);
   end;
   FrameFlags:=aTag[Position+9];
  end;
  SetLength(ID,IDLength);
  for Index:=1 to IDLength do begin
   ID[Index]:=TPasLLMRawByteChar(aTag[(Position+Index)-1]);
  end;
  if aVersion=2 then begin
   inc(Position,6);
  end else begin
   inc(Position,10);
  end;
  if ((ID[1]<'0') or (Size<=0)) or ((Position+Size)>System.Length(aTag)) then begin
   break;
  end;
  FrameEnd:=Position+Size;

  // Its content: resynchronized and without the data length where 2.4 says so; compressed or encrypted frames are
  // passed by
  Frame:=Copy(aTag,Position,Size);
  Position:=FrameEnd;
  if aVersion=4 then begin
   if (FrameFlags and $0c)<>0 then begin
    continue;
   end;
   if (FrameFlags and $02)<>0 then begin
    Frame:=Resynchronize(Frame);
   end;
   if ((FrameFlags and $01)<>0) and (System.Length(Frame)>=4) then begin
    Frame:=Copy(Frame,4,System.Length(Frame)-4);
   end;
  end else if (aVersion=3) and ((FrameFlags and $c0)<>0) then begin
   continue;
  end;
  if System.Length(Frame)<1 then begin
   continue;
  end;
  Encoding:=Frame[0];

  // The frames read
  if (ID='TIT2') or (ID='TT2') then begin
   fTitle:=ID3Text(Frame,1,System.Length(Frame),Encoding,Rest);
  end else if (ID='TBPM') or (ID='TBP') then begin
   Text:=TrimText(ID3Text(Frame,1,System.Length(Frame),Encoding,Rest));
   Val(StringReplace(String(Text),',','.',[]),Number,Code);
   if (Code=0) and (Number>0.0) then begin
    fTempo:=Number;
   end;
  end else if (ID='TKEY') or (ID='TKE') then begin
   fKey:=TrimText(ID3Text(Frame,1,System.Length(Frame),Encoding,Rest));
  end else if (ID='TXXX') or (ID='TXX') then begin
   Description:=ID3Text(Frame,1,System.Length(Frame),Encoding,Rest);
   Value:=ID3Text(Frame,Rest,System.Length(Frame),Encoding,Rest);
   if SameText(String(Description),'iTunSMPB') then begin
    TakeSMPB(Value);
   end;
  end else if ((ID='COMM') or (ID='COM')) and (System.Length(Frame)>=4) then begin
   Description:=ID3Text(Frame,4,System.Length(Frame),Encoding,Rest);
   Value:=ID3Text(Frame,Rest,System.Length(Frame),Encoding,Rest);
   if SameText(String(Description),'iTunSMPB') then begin
    TakeSMPB(Value);
   end;
  end;

 end;
end;

// The tags at the end: ID3v1 (its title where there is no other), and before it Lyrics3 and APEv2, which are left out
// of the audio
procedure TPasLLMAudioMPEGStream.ReadEndTags;
var Size,Position,Rest:TPasLLMInt64;
    Index,Count:TPasLLMInt32;
    Title:TPasLLMUInt8DynamicArray;
    Digits:String;
    Done:boolean;
begin
 Done:=false;
 while not Done do begin
  Done:=true;

  // ID3v1: 128 bytes beginning with TAG
  if ((fAudioEnd-128)>=fAudioStart) and Tag4(fData,fAudioEnd-128,'TAG') then begin
   if System.Length(fTitle)=0 then begin
    Title:=nil;
    SetLength(Title,30);
    Count:=0;
    for Index:=0 to 29 do begin
     if fData[(fAudioEnd-125)+Index]=0 then begin
      break;
     end;
     Title[Count]:=fData[(fAudioEnd-125)+Index];
     inc(Count);
    end;
    SetLength(Title,Count);
    fTitle:=TrimText(ID3Text(Title,0,Count,0,Rest));
   end;
   dec(fAudioEnd,128);
   Done:=false;
  end;

  // APEv2: a footer of 32 bytes with its size (without the header of 32 bytes, where there is one)
  if ((fAudioEnd-32)>=fAudioStart) and Tag4(fData,fAudioEnd-32,'APETAGEX') then begin
   Size:=LittleEndian32(fData,(fAudioEnd-32)+12);
   if (LittleEndian32(fData,(fAudioEnd-32)+20) and TPasLLMUInt32($80000000))<>0 then begin
    inc(Size,32);
   end;
   if (Size>0) and ((fAudioEnd-Size)>=fAudioStart) then begin
    dec(fAudioEnd,Size);
    Done:=false;
   end;
  end;

  // Lyrics3 version 2: its size in six digits before LYRICS200; version 1: LYRICSBEGIN up to LYRICSEND
  if ((fAudioEnd-15)>=fAudioStart) and Tag4(fData,fAudioEnd-9,'LYRICS200') then begin
   Digits:='';
   SetLength(Digits,6);
   for Index:=0 to 5 do begin
    Digits[Index+1]:=Char(fData[(fAudioEnd-15)+Index]);
   end;
   Size:=StrToInt64Def(Digits,-1);
   if (Size>0) and (((fAudioEnd-15)-Size)>=fAudioStart) then begin
    dec(fAudioEnd,15+Size);
    Done:=false;
   end;
  end else if ((fAudioEnd-9)>=fAudioStart) and Tag4(fData,fAudioEnd-9,'LYRICSEND') then begin
   Position:=(fAudioEnd-9)-11;
   while (Position>=Max(fAudioStart,fAudioEnd-5100)) and not Tag4(fData,Position,'LYRICSBEGIN') do begin
    dec(Position);
   end;
   if Position>=Max(fAudioStart,fAudioEnd-5100) then begin
    fAudioEnd:=Position;
    Done:=false;
   end;
  end;

 end;
end;

// A RIFF/WAVE container: where there is one whose format is MPEG, the audio is its data chunk; the fact chunk gives
// the number of samples, an id3 chunk tags
procedure TPasLLMAudioMPEGStream.ReadRIFF;
var Position,ChunkEnd,DataStart,DataEnd,TagEnd:TPasLLMInt64;
    Size:TPasLLMUInt32;
    FormatTag:TPasLLMInt32;
begin
 if not (Tag4(fData,0,'RIFF') and Tag4(fData,8,'WAVE')) then begin
  exit;
 end;
 FormatTag:=0;
 DataStart:=-1;
 DataEnd:=-1;
 Position:=12;
 while (Position+8)<=System.Length(fData) do begin
  Size:=LittleEndian32(fData,Position+4);
  ChunkEnd:=Min((Position+8)+Size,System.Length(fData));
  if (Tag4(fData,Position,'fmt ') and (Size>=2)) and ((ChunkEnd-(Position+8))>=2) then begin
   FormatTag:=fData[Position+8] or (TPasLLMInt32(fData[Position+9]) shl 8);
  end else if Tag4(fData,Position,'data') then begin
   DataStart:=Position+8;
   DataEnd:=ChunkEnd;
  end else if (Tag4(fData,Position,'fact') and (Size>=4)) and ((ChunkEnd-(Position+8))>=4) then begin
   fWaveLength:=LittleEndian32(fData,Position+8);
  end else if Tag4(fData,Position,'id3 ') or Tag4(fData,Position,'ID3 ') then begin
   ReadID3v2(Position+8,TagEnd);
  end;
  Position:=ChunkEnd+(Size and 1);
 end;
 if ((FormatTag=$0050) or (FormatTag=$0055)) and (DataStart>=0) then begin
  fAudioStart:=DataStart;
  fAudioEnd:=DataEnd;
 end;
end;

// Every frame of the stream: from the first confirmed sync word on, frame after frame; where the next header is not
// where the last frame ends, the next confirmed sync word. A part with another sampling frequency or another layer is
// taken where it is confirmed by its own frames
procedure TPasLLMAudioMPEGStream.ScanFrames;
var Position:TPasLLMInt64;
    Header,Last:TPasLLMAudioMPEGHeader;
    Bytes:TPasLLMInt32;
    Sample:TPasLLMInt64;
    Frame:PPasLLMAudioMPEGStreamFrame;
begin
 fFrameCount:=0;
 fFrames:=nil;
 Position:=fAudioStart;
 Sample:=0;
 FillChar(Last,SizeOf(Last),#0);
 while (Position+4)<=fAudioEnd do begin

  // A frame where the last one ended counts where it matches it; else a sync word must be confirmed
  if FrameAt(Position,Header,Bytes) and (((fFrameCount>0) and Last.Matches(Header)) or Confirmed(Position)) then begin
   if Header.FreeFormat and (fFreeFormatBytes=0) then begin
    fFreeFormatBytes:=FreeFormatLength(Position,Header);
    Bytes:=Header.FrameBytes(fFreeFormatBytes);
   end;
   if fFrameCount>=System.Length(fFrames) then begin
    SetLength(fFrames,(fFrameCount*2)+256);
   end;
   Frame:=@fFrames[fFrameCount];
   Frame^.Position:=Position;
   Frame^.Bytes:=Min(Bytes,fAudioEnd-Position);
   Frame^.Sample:=Sample;
   Frame^.Header:=Header;
   inc(fFrameCount);
   inc(Sample,Header.SamplesPerFrame);
   Last:=Header;
   inc(Position,Bytes);
  end else begin
   inc(Position);
  end;

 end;
 SetLength(fFrames,fFrameCount);
end;

// The header of Xing (or Info) behind the side information of the first frame of Layer III, with the LAME tag behind
// it, or one of VBRI 32 bytes behind the header: the frame is no audio then. The LAME tag tells the delay and the
// padding of the encoder in 12 bits each, 21 bytes into its part. In a frame with a CRC the encoders put the header of
// Xing where it would stand without the CRC, and the decoders look for it there; behind the CRC it is taken as well
procedure TPasLLMAudioMPEGStream.ReadXing;
var Frame:TPasLLMAudioMPEGStreamFrame;
    Position,Tag,Lame:TPasLLMInt64;
    Flags:TPasLLMUInt32;
begin
 if fFrameCount=0 then begin
  exit;
 end;
 Frame:=fFrames[0];
 if Frame.Header.Layer<>3 then begin
  exit;
 end;
 Position:=Frame.Position+4;
 if Frame.Header.HasCRC and not (Tag4(fData,Position+PasLLMAudioMPEGLayer3SideInfoBytes(Frame.Header),'Xing') or
                                  Tag4(fData,Position+PasLLMAudioMPEGLayer3SideInfoBytes(Frame.Header),'Info')) then begin
  inc(Position,2);
 end;
 if Frame.Header.IsMPEG1 then begin
  if Frame.Header.Channels=1 then begin
   inc(Position,17);
  end else begin
   inc(Position,32);
  end;
 end else begin
  if Frame.Header.Channels=1 then begin
   inc(Position,9);
  end else begin
   inc(Position,17);
  end;
 end;
 if Tag4(fData,Position,'Xing') or Tag4(fData,Position,'Info') then begin

  // Xing: flags, then frames, bytes, a table of 100 and a quality, each where its flag says
  fFirstFrame:=1;
  Tag:=Position+8;
  Flags:=BigEndian32(fData,Position+4);
  if (Flags and 1)<>0 then begin
   fXingFrames:=BigEndian32(fData,Tag);
   inc(Tag,4);
  end;
  if (Flags and 2)<>0 then begin
   inc(Tag,4);
  end;
  if (Flags and 4)<>0 then begin
   inc(Tag,100);
  end;
  if (Flags and 8)<>0 then begin
   inc(Tag,4);
  end;

  // The LAME tag behind it (also written so by other encoders)
  Lame:=Tag;
  if ((Lame+24)<=(Frame.Position+Frame.Bytes)) and ((Tag4(fData,Lame,'LAME') or Tag4(fData,Lame,'Lavf')) or Tag4(fData,Lame,'Lavc')) then begin
   fEncoderDelay:=(TPasLLMInt32(fData[Lame+21]) shl 4) or (fData[Lame+22] shr 4);
   fEncoderPadding:=((TPasLLMInt32(fData[Lame+22]) and $0f) shl 8) or fData[Lame+23];
   fGaplessLength:=0;
   fGapless:=true;
  end;

 end else if Tag4(fData,Frame.Position+36,'VBRI') then begin

  // VBRI: the number of frames 14 bytes in
  fFirstFrame:=1;
  fXingFrames:=BigEndian32(fData,(Frame.Position+36)+14);

 end;
end;

class function TPasLLMAudioMPEGStream.Detect(const aData:TPasLLMPointer;const aBytes:TPasLLMInt64):boolean;
var Stream:TPasLLMAudioMPEGStream;
    Data:TPasLLMUInt8DynamicArray;
begin
 result:=false;
 if aBytes<4 then begin
  exit;
 end;
 Data:=nil;
 SetLength(Data,Min(aBytes,PasLLMAudioMPEGStreamSearchBytes));
 Move(aData^,Data[0],System.Length(Data));
 if Tag4(Data,0,'ID3') then begin
  result:=true;
  exit;
 end;
 Stream:=TPasLLMAudioMPEGStream.Create;
 try

  // A RIFF/WAVE holds MPEG audio by its format tag alone, which ReadRIFF reads, without its samples scanned for frames
  if Tag4(Data,0,'RIFF') then begin
   Stream.fData:=Data;
   Stream.fAudioStart:=0;
   Stream.fAudioEnd:=System.Length(Data);
   Stream.ReadRIFF;
   if Stream.fAudioStart<=0 then begin
    exit;
   end;
  end;

  result:=Stream.Open(Data) and (Stream.FrameCount>=Min(PasLLMAudioMPEGStreamConfirmFrames,Stream.FrameCount+1));
  if result and Tag4(Data,0,'RIFF') then begin
   result:=Stream.fAudioStart>0;
  end;
 finally
  FreeAndNil(Stream);
 end;
end;

function TPasLLMAudioMPEGStream.Open(const aData:TPasLLMUInt8DynamicArray;const aExtension:TPasLLMUInt8DynamicArray):boolean;
var Position,TagEnd:TPasLLMInt64;
    Frames:TPasLLMInt64;
begin
 fData:=aData;
 fExtension:=aExtension;
 fAudioStart:=0;
 fAudioEnd:=System.Length(fData);
 fTitle:='';
 fKey:='';
 fTempo:=0.0;
 fEncoderDelay:=0;
 fEncoderPadding:=0;
 fGapless:=false;
 fGaplessLength:=0;
 fXingFrames:=0;
 fFirstFrame:=0;
 fFreeFormatBytes:=0;
 fWaveLength:=0;
 fMultichannelProbed:=false;
 fMultichannel:=false;
 FillChar(fMultichannelHeader,SizeOf(fMultichannelHeader),#0);

 // The container or the tags in front, the tags at the end
 ReadRIFF;
 if fAudioStart=0 then begin
  Position:=0;
  while Tag4(fData,Position,'ID3') do begin
   ReadID3v2(Position,TagEnd);
   if TagEnd<=Position then begin
    break;
   end;
   Position:=TagEnd;
  end;
  fAudioStart:=Position;
 end;
 ReadEndTags;

 // The frames, and what the first one says
 ScanFrames;
 result:=fFrameCount>0;
 if not result then begin
  exit;
 end;
 ReadXing;
 if fFirstFrame>=fFrameCount then begin
  fFirstFrame:=0;
 end;
 fHeader:=fFrames[fFirstFrame].Header;
 fSampleRate:=fHeader.SampleRate;
 fChannels:=fHeader.Channels;

 // The length: the frames of the first part, those up to where the sampling frequency changes, less what gapless
 // takes away; the delay of the decoder only where it knows it, in Layer III. Its channels: two where any of its
 // frames has two
 Frames:=0;
 fLength:=0;
 while ((fFirstFrame+Frames)<fFrameCount) and (fFrames[fFirstFrame+Frames].Header.SampleRate=fSampleRate) do begin
  inc(fLength,fFrames[fFirstFrame+Frames].Header.SamplesPerFrame);
  fChannels:=Max(fChannels,fFrames[fFirstFrame+Frames].Header.Channels);
  inc(Frames);
 end;
 fStartSkip:=0;
 if fGapless then begin
  if fHeader.Layer=3 then begin
   fStartSkip:=fEncoderDelay+PasLLMAudioMPEGLayer3DecoderDelay;
  end else begin
   fStartSkip:=fEncoderDelay;
  end;
  if fGaplessLength>0 then begin
   fLength:=Min(fGaplessLength,Max(0,fLength-fStartSkip));
  end else begin
   fLength:=Max(0,(fLength-fEncoderDelay)-fEncoderPadding);
  end;
 end else if (fWaveLength>0) and (fWaveLength<fLength) then begin
  fLength:=fWaveLength;
 end;
 fDecoder.SetExtensionStream(nil,0);
 Seek(0);
end;

// Decodes frame aFrame of the stream with aDecoder, with the frame after it for the extension of Layer III
function TPasLLMAudioMPEGStream.DecodeFrameAt(const aDecoder:TPasLLMAudioMPEGDecoder;const aFrame:TPasLLMInt32):boolean;
var Frame:PPasLLMAudioMPEGStreamFrame;
begin
 Frame:=@fFrames[aFrame];
 if (aFrame+1)<fFrameCount then begin
  result:=aDecoder.DecodeFrame(@fData[Frame^.Position],Frame^.Bytes,@fData[fFrames[aFrame+1].Position],fFrames[aFrame+1].Bytes);
 end else begin
  result:=aDecoder.DecodeFrame(@fData[Frame^.Position],Frame^.Bytes);
 end;
end;

function TPasLLMAudioMPEGStream.ProbeMultichannel:boolean;
var Decoder:TPasLLMAudioMPEGDecoder;
    Frame:TPasLLMInt32;
begin
 if not fMultichannelProbed then begin
  fMultichannelProbed:=true;
  Decoder:=TPasLLMAudioMPEGDecoder.Create;
  try
   Decoder.Multichannel:=true;
   if System.Length(fExtension)>0 then begin
    Decoder.SetExtensionStream(@fExtension[0],System.Length(fExtension));
   end;
   Frame:=fFirstFrame;
   while ((Frame<fFrameCount) and (Frame<(fFirstFrame+12))) and not Decoder.MultichannelDetected do begin
    DecodeFrameAt(Decoder,Frame);
    inc(Frame);
   end;
   fMultichannel:=Decoder.MultichannelDetected;
   if fMultichannel then begin
    fMultichannelHeader:=Decoder.MultichannelHeader;
   end;
  finally
   FreeAndNil(Decoder);
  end;
 end;
 result:=fMultichannel;
end;

function TPasLLMAudioMPEGStream.Decode(const aMultichannel:boolean;out aSegments:TPasLLMAudioMPEGStreamSegments;const aFullRate:boolean):boolean;
var Decoder:TPasLLMAudioMPEGDecoder;
    Frame,Channel,Index,Segment,SegmentCount,PartChannels,Multilingual:TPasLLMInt32;
    Skip,Total,Trim,Position:TPasLLMInt64;
    Part:PPasLLMAudioMPEGStreamSegment;
    Role:TPasLLMAudioMPEGStreamRole;
    Count:TPasLLMInt32;
    Temporary:TPasLLMAudioMPEGStreamChannel;

 // The role of a channel of the decoder
 function RoleOf(const aOutput:TPasLLMAudioMPEGMultichannelOutput):TPasLLMAudioMPEGStreamRole;
 begin
  case aOutput of
   TPasLLMAudioMPEGMultichannelOutput.Left:begin
    result:=TPasLLMAudioMPEGStreamRole.Left;
   end;
   TPasLLMAudioMPEGMultichannelOutput.Right:begin
    result:=TPasLLMAudioMPEGStreamRole.Right;
   end;
   TPasLLMAudioMPEGMultichannelOutput.Center:begin
    result:=TPasLLMAudioMPEGStreamRole.Center;
   end;
   TPasLLMAudioMPEGMultichannelOutput.LeftSurround:begin
    if Decoder.MultichannelDetected and (Decoder.MultichannelHeader.Surround=1) then begin
     result:=TPasLLMAudioMPEGStreamRole.Surround;
    end else begin
     result:=TPasLLMAudioMPEGStreamRole.LeftSurround;
    end;
   end;
   TPasLLMAudioMPEGMultichannelOutput.RightSurround:begin
    result:=TPasLLMAudioMPEGStreamRole.RightSurround;
   end;
   TPasLLMAudioMPEGMultichannelOutput.Left2:begin
    result:=TPasLLMAudioMPEGStreamRole.Left2;
   end;
   else begin
    result:=TPasLLMAudioMPEGStreamRole.Right2;
   end;
  end;
 end;

 // The channel of role aRole (and multilingual index aIndex) in the current part, -1 where it has none
 function IndexOf(const aRole:TPasLLMAudioMPEGStreamRole;const aIndex:TPasLLMInt32):TPasLLMInt32;
 var Index:TPasLLMInt32;
 begin
  for Index:=0 to PartChannels-1 do begin
   if (Part^.Channels[Index].Role=aRole) and (Part^.Channels[Index].Index=aIndex) then begin
    result:=Index;
    exit;
   end;
  end;
  result:=-1;
 end;

 // The same, made where it is not there yet, silent up to where the part stands; a right channel that comes after
 // mono frames begins as a copy of the left one
 function ChannelOf(const aRole:TPasLLMAudioMPEGStreamRole;const aIndex,aFactor:TPasLLMInt32):TPasLLMInt32;
 var Left:TPasLLMInt32;
     Channel:PPasLLMAudioMPEGStreamChannel;
 begin
  result:=IndexOf(aRole,aIndex);
  if result>=0 then begin
   exit;
  end;
  result:=PartChannels;
  if System.Length(Part^.Channels)<=result then begin
   SetLength(Part^.Channels,(result*2)+4);
  end;
  inc(PartChannels);
  Channel:=@Part^.Channels[result];
  Channel^.Role:=aRole;
  Channel^.Index:=aIndex;
  Channel^.Factor:=aFactor;
  Channel^.SampleRate:=Part^.SampleRate div aFactor;
  Channel^.Samples:=nil;
  if aRole=TPasLLMAudioMPEGStreamRole.Right then begin
   Left:=IndexOf(TPasLLMAudioMPEGStreamRole.Left,0);
   if Left>=0 then begin
    Channel^.Samples:=Copy(Part^.Channels[Left].Samples);
   end;
  end;
 end;

 // aCount samples at aSource into channel aChannel of the part from sample aAt on (in its own rate)
 procedure Put(const aChannel:TPasLLMInt32;const aSource:PPasLLMFloat;const aCount:TPasLLMInt32;const aAt:TPasLLMInt64);
 var Index:TPasLLMInt32;
     Samples:PPasLLMAudioMPEGStreamChannel;
 begin
  Samples:=@Part^.Channels[aChannel];
  if System.Length(Samples^.Samples)<(aAt+aCount) then begin
   SetLength(Samples^.Samples,Max(aAt+aCount,System.Length(Samples^.Samples)*2));
  end;
  for Index:=0 to aCount-1 do begin
   Samples^.Samples[aAt+Index]:=PPasLLMFloatArray(aSource)^[Index];
  end;
 end;

begin
 result:=false;
 aSegments:=nil;
 if fFrameCount=0 then begin
  exit;
 end;
 Decoder:=TPasLLMAudioMPEGDecoder.Create;
 try
  Decoder.Multichannel:=aMultichannel;
  if aMultichannel and (System.Length(fExtension)>0) then begin
   Decoder.SetExtensionStream(@fExtension[0],System.Length(fExtension));
  end;

  // Frame by frame into parts: a new part where the sampling frequency changes; every channel by its role, the low
  // frequency and the multilingual channels at their own rate
  Segment:=-1;
  SegmentCount:=0;
  PartChannels:=0;
  Part:=nil;
  Position:=0;
  for Frame:=fFirstFrame to fFrameCount-1 do begin

   // A frame the decoder cannot take stays silent, so that the time goes on
   if not DecodeFrameAt(Decoder,Frame) then begin
    if (Segment>=0) and (fFrames[Frame].Header.SampleRate=Part^.SampleRate) then begin
     inc(Position,fFrames[Frame].Header.SamplesPerFrame);
    end;
    continue;
   end;
   if Decoder.Samples=0 then begin
    continue;
   end;
   if (Segment<0) or (Decoder.SampleRate<>Part^.SampleRate) then begin
    if Segment>=0 then begin
     Part^.Length:=Position;
     SetLength(Part^.Channels,PartChannels);
    end;
    inc(Segment);
    if SegmentCount<=Segment then begin
     SegmentCount:=(Segment*2)+4;
     SetLength(aSegments,SegmentCount);
    end;
    Part:=@aSegments[Segment];
    Part^.SampleRate:=Decoder.SampleRate;
    Part^.Channels:=nil;
    PartChannels:=0;
    Position:=0;
   end;
   for Channel:=0 to Decoder.Channels-1 do begin
    if Decoder.Channels=1 then begin
     Role:=TPasLLMAudioMPEGStreamRole.Left;
    end else begin
     Role:=RoleOf(Decoder.Roles[Channel]);
    end;
    Put(ChannelOf(Role,0,1),Decoder.Output[Channel],Decoder.Samples,Position);
   end;
   if Decoder.Channels=1 then begin
    // A mono frame in a part that has two channels goes to both
    Channel:=IndexOf(TPasLLMAudioMPEGStreamRole.Right,0);
    if Channel>=0 then begin
     Put(Channel,Decoder.Output[0],Decoder.Samples,Position);
    end;
   end;
   if Decoder.LFE then begin
    Put(ChannelOf(TPasLLMAudioMPEGStreamRole.LFE,0,Decoder.Samples div PasLLMAudioMPEGLFESamples),Decoder.LFEOutput,
        PasLLMAudioMPEGLFESamples,(Position*PasLLMAudioMPEGLFESamples) div Decoder.Samples);
   end;
   for Multilingual:=0 to Decoder.MultilingualChannels-1 do begin
    Put(ChannelOf(TPasLLMAudioMPEGStreamRole.Multilingual,Multilingual,Decoder.Samples div Decoder.MultilingualSamples),
        Decoder.MultilingualOutput[Multilingual],Decoder.MultilingualSamples,
        (Position*Decoder.MultilingualSamples) div Decoder.Samples);
   end;
   inc(Position,Decoder.Samples);
  end;
  if Segment<0 then begin
   aSegments:=nil;
   exit;
  end;
  Part^.Length:=Position;
  SetLength(Part^.Channels,PartChannels);
  SetLength(aSegments,Segment+1);

  // Every channel as long as its part (in its own rate), silent where it began later; at the rate of the part where
  // it is asked for
  for Segment:=0 to System.Length(aSegments)-1 do begin
   Part:=@aSegments[Segment];
   for Channel:=0 to System.Length(Part^.Channels)-1 do begin
    Total:=Part^.Length div Part^.Channels[Channel].Factor;
    Index:=System.Length(Part^.Channels[Channel].Samples);
    SetLength(Part^.Channels[Channel].Samples,Total);
    while Index<Total do begin
     Part^.Channels[Channel].Samples[Index]:=0.0;
     inc(Index);
    end;
    if aFullRate and (Part^.Channels[Channel].Factor>1) then begin
     Part^.Channels[Channel].Samples:=Interpolate(Part^.Channels[Channel].Samples,Part^.Channels[Channel].Factor,Part^.Length);
     Part^.Channels[Channel].Factor:=1;
     Part^.Channels[Channel].SampleRate:=Part^.SampleRate;
    end;
   end;
  end;

  // Gapless: the delay at the beginning of the first part left out, its length as it says
  if fGapless and (System.Length(aSegments)>0) then begin
   Part:=@aSegments[0];
   Skip:=Min(fStartSkip,Part^.Length);
   Total:=Min(fLength,Part^.Length-Skip);
   if System.Length(aSegments)>1 then begin
    Total:=Part^.Length-Skip;
   end;
   for Channel:=0 to System.Length(Part^.Channels)-1 do begin
    Trim:=Skip div Part^.Channels[Channel].Factor;
    Count:=Total div Part^.Channels[Channel].Factor;
    Part^.Channels[Channel].Samples:=Copy(Part^.Channels[Channel].Samples,Trim,Count);
   end;
   Part^.Length:=Total;
  end else if ((fWaveLength>0) and (System.Length(aSegments)=1)) and (fWaveLength<aSegments[0].Length) then begin
   Part:=@aSegments[0];
   for Channel:=0 to System.Length(Part^.Channels)-1 do begin
    Count:=fWaveLength div Part^.Channels[Channel].Factor;
    SetLength(Part^.Channels[Channel].Samples,Count);
   end;
   Part^.Length:=fWaveLength;
  end;

  // The channels of each part in the order of WAV, the multilingual ones last
  for Segment:=0 to System.Length(aSegments)-1 do begin
   Part:=@aSegments[Segment];
   for Index:=1 to System.Length(Part^.Channels)-1 do begin
    Channel:=Index;
    while (Channel>0) and
          ((ord(Part^.Channels[Channel-1].Role)>ord(Part^.Channels[Channel].Role)) or
           ((Part^.Channels[Channel-1].Role=Part^.Channels[Channel].Role) and (Part^.Channels[Channel-1].Index>Part^.Channels[Channel].Index))) do begin
     Temporary:=Part^.Channels[Channel-1];
     Part^.Channels[Channel-1]:=Part^.Channels[Channel];
     Part^.Channels[Channel]:=Temporary;
     dec(Channel);
    end;
   end;
  end;

  result:=true;
 finally
  FreeAndNil(Decoder);
 end;
end;

// The frame to begin decoding at so that aFrame comes out as from the beginning. The synthesis remembers 16 slots of
// subband samples, two frames of Layer I, one of the others; in Layer III those must come out whole, and a granule
// only does with the overlap of the one before it, so two granules before aFrame must be decoded: one frame of MPEG-1,
// two of MPEG-2 and 2.5. The first of them needs its main data, which main_data_begin reaches back for into the frames
// before, as far as they are of Layer III
function TPasLLMAudioMPEGStream.PrerollFrame(const aFrame:TPasLLMInt32):TPasLLMInt32;
var Previous,Back,Count:TPasLLMInt32;
    Need,Have:TPasLLMInt64;
    Header:TPasLLMAudioMPEGHeader;
    Position:TPasLLMInt64;
begin
 Header:=fFrames[aFrame].Header;
 if (Header.Layer=1) or ((Header.Layer=3) and not Header.IsMPEG1) then begin
  Count:=2;
 end else begin
  Count:=1;
 end;
 result:=Max(fFirstFrame,aFrame-Count);
 if ((aFrame<=fFirstFrame) or (Header.Layer<>3)) or (fFrames[result].Header.Layer<>3) then begin
  exit;
 end;
 Previous:=result;
 Header:=fFrames[Previous].Header;
 Position:=fFrames[Previous].Position+4;
 if Header.HasCRC then begin
  inc(Position,2);
 end;
 if (Position+1)>=System.Length(fData) then begin
  Need:=0;
 end else if Header.IsMPEG1 then begin
  Need:=(TPasLLMUInt32(fData[Position]) shl 1) or (fData[Position+1] shr 7);
 end else begin
  Need:=fData[Position];
 end;
 Have:=0;
 Back:=Previous;
 while ((Have<Need) and (Back>fFirstFrame)) and (fFrames[Back-1].Header.Layer=3) do begin
  dec(Back);
  Header:=fFrames[Back].Header;
  Position:=(fFrames[Back].Bytes-4)-PasLLMAudioMPEGLayer3SideInfoBytes(Header);
  if Header.HasCRC then begin
   dec(Position,2);
  end;
  inc(Have,Max(0,Position));
 end;
 result:=Back;
end;

procedure TPasLLMAudioMPEGStream.Seek(const aSample:TPasLLMInt64);
var Raw:TPasLLMInt64;
    Low,High,Middle,Frame,Start:TPasLLMInt32;
begin
 fReadPosition:=Max(0,aSample);
 fReadBufferSamples:=0;
 fReadBufferStart:=0;
 fDecoder.Reset;
 fDecoder.Multichannel:=false;
 if fFrameCount=0 then begin
  fReadFrame:=0;
  exit;
 end;

 // The frame of the sample, found among the frames by halving, and where to begin before it
 Raw:=(fReadPosition+fStartSkip)+fFrames[fFirstFrame].Sample;
 Low:=fFirstFrame;
 High:=fFrameCount-1;
 while Low<High do begin
  Middle:=((Low+High)+1) shr 1;
  if fFrames[Middle].Sample<=Raw then begin
   Low:=Middle;
  end else begin
   High:=Middle-1;
  end;
 end;
 Frame:=Low;
 Start:=PrerollFrame(Frame);

 // The frames before it decoded for their state, their samples not needed
 fReadFrame:=Start;
 while fReadFrame<Frame do begin
  DecodeFrameAt(fDecoder,fReadFrame);
  inc(fReadFrame);
 end;
end;

function TPasLLMAudioMPEGStream.Read(const aBuffers:array of PPasLLMFloat;const aCount:TPasLLMInt32):TPasLLMInt32;
var Raw,Offset,Available:TPasLLMInt64;
    Channel,Count,Source:TPasLLMInt32;
begin
 result:=0;
 while (result<aCount) and (fReadPosition<fLength) do begin

  // Where the next sample lies in the frames
  Raw:=(fReadPosition+fStartSkip)+fFrames[fFirstFrame].Sample;
  if (fReadBufferSamples=0) or (Raw>=(fReadBufferStart+fReadBufferSamples)) then begin
   if fReadFrame>=fFrameCount then begin
    break;
   end;
   fReadBufferStart:=fFrames[fReadFrame].Sample;
   fReadBufferSamples:=0;
   if DecodeFrameAt(fDecoder,fReadFrame) then begin
    fReadBufferSamples:=fDecoder.Samples;
    for Channel:=0 to 1 do begin
     Source:=Min(Channel,fDecoder.Channels-1);
     Move(fDecoder.Output[Source]^,fReadBuffer[Channel,0],fReadBufferSamples*SizeOf(TPasLLMFloat));
    end;
   end else begin
    // A frame the decoder cannot take stays silent
    fReadBufferSamples:=Min(fFrames[fReadFrame].Header.SamplesPerFrame,PasLLMAudioMPEGMaximumFrameSamples);
    for Channel:=0 to 1 do begin
     FillChar(fReadBuffer[Channel,0],fReadBufferSamples*SizeOf(TPasLLMFloat),#0);
    end;
   end;
   inc(fReadFrame);
   if fReadBufferSamples=0 then begin
    continue;
   end;
  end;
  if Raw<fReadBufferStart then begin
   break;
  end;

  // As many as this frame has
  Offset:=Raw-fReadBufferStart;
  Available:=Min(Min(TPasLLMInt64(fReadBufferSamples)-Offset,TPasLLMInt64(aCount-result)),fLength-fReadPosition);
  Count:=Available;
  for Channel:=0 to System.Length(aBuffers)-1 do begin
   Move(fReadBuffer[Min(Channel,1),Offset],PPasLLMFloatArray(aBuffers[Channel])^[result],Count*SizeOf(TPasLLMFloat));
  end;
  inc(result,Count);
  inc(fReadPosition,Count);

 end;
end;

function PasLLMIsMPEGAudio(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;
var Data:PPasLLMUInt8Array;
    Position,Limit,Next,After:TPasLLMSizeInt;
    Header,NextHeader,AfterHeader:TPasLLMAudioMPEGHeader;
    Bytes,Distance:TPasLLMInt32;
begin
 result:=false;
 if (not assigned(aData)) or (aSize<4) then begin
  exit;
 end;
 Data:=aData;

 // An ID3v2 tag in front, or MPEG audio in a RIFF/WAVE container
 if ((aSize>=10) and ((PasLLMAudioRead32BE(@Data^[0]) shr 8)=$494433)) and ((Data^[3]>=2) and (Data^[3]<=4)) then begin
  result:=true;
  exit;
 end;
 if RIFFHoldsMPEG(Data,aSize) then begin
  result:=true;
  exit;
 end;

 // Else three frames one after the other, the first within the first 64 KiB, or two where the data ends behind the
 // second: by the length each header gives, or in the free format at the distance to the next header that matches,
 // where all three have to be there, as a header that matches turns up by chance within the distances searched
 Limit:=Min(aSize-4,PasLLMAudioMPEGDetectBytes);
 for Position:=0 to Limit do begin
  if Data^[Position]=$ff then begin
   Header:=TPasLLMAudioMPEGHeader.FromData(@Data^[Position]);
   if Header.Valid then begin
    if Header.FreeFormat then begin
     for Distance:=4 to 16384 do begin
      Next:=Position+Distance;
      if (Next+4)>aSize then begin
       break;
      end;
      NextHeader:=TPasLLMAudioMPEGHeader.FromData(@Data^[Next]);
      if Header.Matches(NextHeader) then begin
       After:=(Next+(Distance-Header.PaddingBytes))+NextHeader.PaddingBytes;
       if (After+4)<=aSize then begin
        AfterHeader:=TPasLLMAudioMPEGHeader.FromData(@Data^[After]);
        if Header.Matches(AfterHeader) then begin
         result:=true;
         exit;
        end;
       end;
      end;
     end;
    end else begin
     Bytes:=Header.FrameBytes(0);
     Next:=Position+Bytes;
     if (Bytes>4) and ((Next+4)<=aSize) then begin
      NextHeader:=TPasLLMAudioMPEGHeader.FromData(@Data^[Next]);
      if Header.Matches(NextHeader) then begin
       After:=Next+NextHeader.FrameBytes(0);
       if (After+4)>aSize then begin
        result:=true;
        exit;
       end;
       AfterHeader:=TPasLLMAudioMPEGHeader.FromData(@Data^[After]);
       if Header.Matches(AfterHeader) then begin
        result:=true;
        exit;
       end;
      end;
     end;
    end;
   end;
  end;
 end;
end;

function PasLLMDecodeMPEG(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;
var Stream:TPasLLMAudioMPEGStream;
    Data:TPasLLMUInt8DynamicArray;
    Segments:TPasLLMAudioMPEGStreamSegments;
    Segment:PPasLLMAudioMPEGStreamSegment;
    Channel:TPasLLMInt32;
    Index,Count:TPasLLMSizeInt;
    Target:PPasLLMFloatArray;
    Source:TPasLLMAudioMPEGValues;
begin
 result:=false;
 aAudio.SampleRate:=0;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 if (not assigned(aData)) or (aSize<4) then begin
  exit;
 end;
 try
  Data:=nil;
  SetLength(Data,aSize);
  Move(aData^,Data[0],aSize);
  Segments:=nil;
  Stream:=TPasLLMAudioMPEGStream.Create;
  try

   // The whole stream with all channels, those of a lower rate brought to the rate of their part
   if not (Stream.Open(Data) and Stream.Decode(true,Segments,true)) then begin
    exit;
   end;
   if (System.Length(Segments)<1) or (System.Length(Segments[0].Channels)<1) then begin
    exit;
   end;

   // The first part, channel by channel
   Segment:=@Segments[0];
   aAudio.SampleRate:=Segment^.SampleRate;
   aAudio.Channels:=System.Length(Segment^.Channels);
   aAudio.Frames:=Segment^.Length;
   SetLength(aAudio.Samples,aAudio.Frames*aAudio.Channels);
   for Channel:=0 to aAudio.Channels-1 do begin
    Source:=Segment^.Channels[Channel].Samples;
    Target:=@aAudio.Samples[Channel*aAudio.Frames];
    Count:=Min(aAudio.Frames,System.Length(Source));
    for Index:=0 to Count-1 do begin
     Target^[Index]:=Source[Index];
    end;
    for Index:=Count to aAudio.Frames-1 do begin
     Target^[Index]:=0.0;
    end;
   end;
   aAudio.Validate;
   result:=true;

  finally
   FreeAndNil(Stream);
  end;
 except
  on Exception do begin
   result:=false;
  end;
 end;
 if not result then begin
  aAudio.SampleRate:=0;
  aAudio.Channels:=0;
  aAudio.Frames:=0;
  aAudio.Samples:=nil;
 end;
end;

end.
