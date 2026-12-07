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
unit PasLLM.Audio.Codec;
{$i PasLLM.inc}

// The audio codecs behind one interface: the format of a file by its content or by the extension of its name,
// decoding of any supported format and encoding by format or extension.
//
// Decoded: WAV (RIFF, RF64, BW64), AIFF and AIFF-C, FLAC (native and in Ogg), MPEG audio Layer 1 to 3, Ogg Vorbis and
// Ogg Opus. Encoded: WAV and AIFF in the sample formats of TPasLLMAudioSampleFormat, FLAC of 8 to 32 bits, MP3 at
// a bit rate, Ogg Vorbis at a quality and Ogg Opus at a bit rate.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Metadata;

type TPasLLMAudioFileFormat=
      (
       Unknown,
       WAV,
       AIFF,
       FLAC,
       MPEG,
       Vorbis,
       Opus
      );
     PPasLLMAudioFileFormat=^TPasLLMAudioFileFormat;

     // How a file is encoded. Bits: 8, 16, 24 or 32 for integer WAV, AIFF and FLAC; Float with 32 or
     // 64 bits for WAV and AIFF. Quality: the bit rate in kbit/s for MP3 and Opus, the quality from -1 to 10 for
     // Vorbis; zero or below takes the default of the format. Metadata: cue points, sampler, acid and bext chunks for
     // WAV and AIFF, where assigned.
     TPasLLMAudioEncodeOptions=record
      Bits:TPasLLMInt32;
      Float:boolean;
      Quality:TPasLLMDouble;
      Tags:TPasLLMAudioTags;
      Metadata:PPasLLMAudioMetadata;
     end;
     PPasLLMAudioEncodeOptions=^TPasLLMAudioEncodeOptions;

const // The defaults of the lossy formats: MP3 at 192 kbit/s, Vorbis at quality 6, Opus at 128 kbit/s
      PasLLMAudioDefaultMP3BitRate=192;

      PasLLMAudioDefaultVorbisQuality=6.0;

      PasLLMAudioDefaultOpusBitRate=128;

// Encoding options of 16-bit integers at the defaults of the lossy formats, without tags and metadata.
function PasLLMAudioDefaultEncodeOptions:TPasLLMAudioEncodeOptions;

// The format of the file at aData by its content.
function PasLLMAudioFileFormatFromData(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):TPasLLMAudioFileFormat;

// The format a file name names by its extension: .wav, .aif/.aiff/.aifc, .flac/.oga, .mp3/.mp2/.mp1, .ogg, .opus.
function PasLLMAudioFileFormatFromFileName(const aFileName:string):TPasLLMAudioFileFormat;

// The format a file name names for writing: only the extensions whose content the encoders write, .wav, .aif/.aiff,
// .flac, .mp3, .ogg (Vorbis) and .opus; unknown for the others, such as .aifc, .oga or .mp2.
function PasLLMAudioOutputFileFormatFromFileName(const aFileName:string):TPasLLMAudioFileFormat;

// The name of a format, for messages.
function PasLLMAudioFileFormatName(const aFormat:TPasLLMAudioFileFormat):string;

// Decodes the file at aData by its content; false where no codec takes it.
function PasLLMDecodeAudio(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;

// Reads and decodes a file; raises EPasLLMAudio where it cannot be read or decoded.
function PasLLMLoadAudioFile(const aFileName:string):TPasLLMAudioSamples;

// Encodes in aFormat; false where the format cannot hold the audio with these options.
function PasLLMEncodeAudio(const aAudio:TPasLLMAudioSamples;const aFormat:TPasLLMAudioFileFormat;
                           const aOptions:TPasLLMAudioEncodeOptions;out aData:TPasLLMUInt8DynamicArray):boolean;

// Encodes in the format of the extension of aFileName and writes the file through a temporary name in its folder, so
// that no half-written file remains; raises EPasLLMAudio where it cannot.
procedure PasLLMSaveAudioFile(const aFileName:string;const aAudio:TPasLLMAudioSamples;const aOptions:TPasLLMAudioEncodeOptions);

// The same in aFormat, whatever the extension.
procedure PasLLMSaveAudioFileAs(const aFileName:string;const aFormat:TPasLLMAudioFileFormat;const aAudio:TPasLLMAudioSamples;
                                const aOptions:TPasLLMAudioEncodeOptions);

implementation

uses {$ifdef windows}Windows,{$endif}
     Classes,
     Math,
     PasLLM.Audio.Ogg,
     PasLLM.Audio.WAV,
     PasLLM.Audio.AIFF,
     PasLLM.Audio.FLAC,
     PasLLM.Audio.MPEG,
     PasLLM.Audio.MP3Encoder,
     PasLLM.Audio.Vorbis,
     PasLLM.Audio.Opus;

// For 3 to 8 channels, the channel in the order of Vorbis I (section 4.3.9), which Ogg Opus takes over for its
// mapping family 1, of each channel in the order of WAV (FL FR FC LFE BL BR SL SR; 7 channels with BC instead of BL BR).
const VorbisToWAVOrder:array[3..8,0..7] of TPasLLMInt32=
       (
        (0,2,1,0,0,0,0,0),
        (0,1,2,3,0,0,0,0),
        (0,2,1,3,4,0,0,0),
        (0,2,1,5,3,4,0,0),
        (0,2,1,6,5,3,4,0),
        (0,2,1,7,5,6,3,4)
       );

// aAudio with its channels from Vorbis order into WAV order (aToWAV) or back; unchanged for other channel counts.
function ReorderVorbisChannels(const aAudio:TPasLLMAudioSamples;const aToWAV:boolean):TPasLLMAudioSamples;
var Channel,Source,Target:TPasLLMInt32;
begin
 result:=aAudio;
 if (aAudio.Channels<3) or (aAudio.Channels>8) or (aAudio.Frames=0) then begin
  exit;
 end;
 result.Samples:=nil;
 SetLength(result.Samples,length(aAudio.Samples));
 for Channel:=0 to aAudio.Channels-1 do begin
  if aToWAV then begin
   Source:=VorbisToWAVOrder[aAudio.Channels][Channel];
   Target:=Channel;
  end else begin
   Source:=Channel;
   Target:=VorbisToWAVOrder[aAudio.Channels][Channel];
  end;
  Move(aAudio.Samples[Source*aAudio.Frames],result.Samples[Target*aAudio.Frames],aAudio.Frames*SizeOf(TPasLLMFloat));
 end;
end;

function PasLLMAudioDefaultEncodeOptions:TPasLLMAudioEncodeOptions;
begin
 result.Bits:=16;
 result.Float:=false;
 result.Quality:=0.0;
 result.Tags.Title:='';
 result.Tags.Artist:='';
 result.Tags.Album:='';
 result.Tags.Genre:='';
 result.Tags.Year:='';
 result.Tags.Comment:='';
 result.Tags.Software:='';
 result.Metadata:=nil;
end;

function PasLLMAudioFileFormatFromData(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):TPasLLMAudioFileFormat;
var Data:PPasLLMUInt8Array;
    Start:TPasLLMSizeInt;
begin
 result:=TPasLLMAudioFileFormat.Unknown;
 Data:=aData;
 if (not assigned(Data)) or (aSize<4) then begin
  exit;
 end;
 if PasLLMIsWAV(aData,aSize) then begin
  result:=TPasLLMAudioFileFormat.WAV;
 end else if PasLLMIsAIFF(aData,aSize) then begin
  result:=TPasLLMAudioFileFormat.AIFF;
 end else if (Data^[0]=ord('O')) and (Data^[1]=ord('g')) and (Data^[2]=ord('g')) and (Data^[3]=ord('S')) then begin
  case PasLLMOggDetectCodec(aData,aSize) of
   TPasLLMOggCodec.Opus:begin
    result:=TPasLLMAudioFileFormat.Opus;
   end;
   TPasLLMOggCodec.Vorbis:begin
    result:=TPasLLMAudioFileFormat.Vorbis;
   end;
   TPasLLMOggCodec.FLAC:begin
    result:=TPasLLMAudioFileFormat.FLAC;
   end;
   else begin
   end;
  end;
 end else begin

  // FLAC, also behind an ID3v2 tag, which MPEG streams carry as well
  Start:=0;
  if (aSize>=10) and (Data^[0]=ord('I')) and (Data^[1]=ord('D')) and (Data^[2]=ord('3')) then begin
   Start:=10+((((TPasLLMSizeInt(Data^[6] and $7f) shl 21) or (TPasLLMSizeInt(Data^[7] and $7f) shl 14)) or
               (TPasLLMSizeInt(Data^[8] and $7f) shl 7)) or TPasLLMSizeInt(Data^[9] and $7f));
   if (Data^[5] and $10)<>0 then begin
    inc(Start,10);
   end;
  end;
  if ((Start+4)<=aSize) and (Data^[Start]=ord('f')) and (Data^[Start+1]=ord('L')) and (Data^[Start+2]=ord('a')) and
     (Data^[Start+3]=ord('C')) then begin
   result:=TPasLLMAudioFileFormat.FLAC;
  end else if PasLLMIsMPEGAudio(aData,aSize) then begin
   result:=TPasLLMAudioFileFormat.MPEG;
  end;

 end;
end;

function PasLLMAudioFileFormatFromFileName(const aFileName:string):TPasLLMAudioFileFormat;
var Extension:string;
begin
 Extension:=LowerCase(ExtractFileExt(aFileName));
 if Extension='.wav' then begin
  result:=TPasLLMAudioFileFormat.WAV;
 end else if (Extension='.aif') or (Extension='.aiff') or (Extension='.aifc') then begin
  result:=TPasLLMAudioFileFormat.AIFF;
 end else if (Extension='.flac') or (Extension='.oga') then begin
  result:=TPasLLMAudioFileFormat.FLAC;
 end else if (Extension='.mp3') or (Extension='.mp2') or (Extension='.mp1') then begin
  result:=TPasLLMAudioFileFormat.MPEG;
 end else if Extension='.ogg' then begin
  result:=TPasLLMAudioFileFormat.Vorbis;
 end else if Extension='.opus' then begin
  result:=TPasLLMAudioFileFormat.Opus;
 end else begin
  result:=TPasLLMAudioFileFormat.Unknown;
 end;
end;

function PasLLMAudioOutputFileFormatFromFileName(const aFileName:string):TPasLLMAudioFileFormat;
var Extension:string;
begin
 Extension:=LowerCase(ExtractFileExt(aFileName));
 if (Extension='.wav') or (Extension='.aif') or (Extension='.aiff') or (Extension='.flac') or (Extension='.mp3') or
    (Extension='.ogg') or (Extension='.opus') then begin
  result:=PasLLMAudioFileFormatFromFileName(aFileName);
 end else begin
  result:=TPasLLMAudioFileFormat.Unknown;
 end;
end;

function PasLLMAudioFileFormatName(const aFormat:TPasLLMAudioFileFormat):string;
begin
 case aFormat of
  TPasLLMAudioFileFormat.WAV:begin
   result:='WAV';
  end;
  TPasLLMAudioFileFormat.AIFF:begin
   result:='AIFF';
  end;
  TPasLLMAudioFileFormat.FLAC:begin
   result:='FLAC';
  end;
  TPasLLMAudioFileFormat.MPEG:begin
   result:='MPEG audio';
  end;
  TPasLLMAudioFileFormat.Vorbis:begin
   result:='Ogg Vorbis';
  end;
  TPasLLMAudioFileFormat.Opus:begin
   result:='Ogg Opus';
  end;
  else begin
   result:='unknown';
  end;
 end;
end;

function PasLLMDecodeAudio(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples):boolean;
var Bits:TPasLLMInt32;
    Float:boolean;
begin
 result:=false;
 aAudio.SampleRate:=0;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 case PasLLMAudioFileFormatFromData(aData,aSize) of
  TPasLLMAudioFileFormat.WAV:begin
   result:=PasLLMDecodeWAV(aData,aSize,aAudio,Bits,Float);
  end;
  TPasLLMAudioFileFormat.AIFF:begin
   result:=PasLLMDecodeAIFF(aData,aSize,aAudio,Bits,Float);
  end;
  TPasLLMAudioFileFormat.FLAC:begin
   result:=PasLLMDecodeFLAC(aData,aSize,aAudio,Bits);
  end;
  TPasLLMAudioFileFormat.MPEG:begin
   result:=PasLLMDecodeMPEG(aData,aSize,aAudio);
  end;
  TPasLLMAudioFileFormat.Vorbis:begin
   result:=PasLLMDecodeVorbis(aData,aSize,aAudio);
   if result then begin
    aAudio:=ReorderVorbisChannels(aAudio,true);
   end;
  end;
  TPasLLMAudioFileFormat.Opus:begin
   result:=PasLLMDecodeOpus(aData,aSize,aAudio);
   if result then begin
    aAudio:=ReorderVorbisChannels(aAudio,true);
   end;
  end;
  else begin
  end;
 end;
 if result and ((aAudio.SampleRate<=0) or (aAudio.Channels<=0) or (length(aAudio.Samples)<>(aAudio.Frames*aAudio.Channels))) then begin
  result:=false;
 end;
end;

function PasLLMLoadAudioFile(const aFileName:string):TPasLLMAudioSamples;
var Stream:TFileStream;
    Data:TPasLLMUInt8DynamicArray;
    Size:TPasLLMInt64;
begin
 Data:=nil;
 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Size:=Stream.Size;
  if Size<>TPasLLMSizeInt(Size) then begin
   raise EPasLLMAudio.Create('Audio file too large: '+aFileName);
  end;
  SetLength(Data,Size);
  if Size>0 then begin
   Stream.ReadBuffer(Data[0],Size);
  end;
 finally
  FreeAndNil(Stream);
 end;
 if (length(Data)=0) or (not PasLLMDecodeAudio(@Data[0],length(Data),result)) then begin
  raise EPasLLMAudio.Create('Unsupported or damaged audio file: '+aFileName);
 end;
end;

function PasLLMEncodeAudio(const aAudio:TPasLLMAudioSamples;const aFormat:TPasLLMAudioFileFormat;
                           const aOptions:TPasLLMAudioEncodeOptions;out aData:TPasLLMUInt8DynamicArray):boolean;
var SampleFormat:TPasLLMAudioSampleFormat;
    Quality:TPasLLMDouble;
begin

 result:=false;
 aData:=nil;
 aAudio.Validate;

 // The sample format of WAV and AIFF
 if aOptions.Float then begin
  if aOptions.Bits=64 then begin
   SampleFormat:=TPasLLMAudioSampleFormat.Float64;
  end else if aOptions.Bits=32 then begin
   SampleFormat:=TPasLLMAudioSampleFormat.Float32;
  end else begin
   exit;
  end;
 end else begin
  case aOptions.Bits of
   8:begin
    SampleFormat:=TPasLLMAudioSampleFormat.PCM8;
   end;
   16:begin
    SampleFormat:=TPasLLMAudioSampleFormat.PCM16;
   end;
   24:begin
    SampleFormat:=TPasLLMAudioSampleFormat.PCM24;
   end;
   32:begin
    SampleFormat:=TPasLLMAudioSampleFormat.PCM32;
   end;
   else begin
    exit;
   end;
  end;
 end;

 Quality:=aOptions.Quality;
 case aFormat of
  TPasLLMAudioFileFormat.WAV:begin
   result:=PasLLMEncodeWAV(aAudio,SampleFormat,aOptions.Tags,aOptions.Metadata,aData);
  end;
  TPasLLMAudioFileFormat.AIFF:begin
   result:=PasLLMEncodeAIFF(aAudio,SampleFormat,aOptions.Tags,aOptions.Metadata,aData);
  end;
  TPasLLMAudioFileFormat.FLAC:begin
   if (not aOptions.Float) and (aOptions.Bits in [8,16,24,32]) then begin
    result:=PasLLMEncodeFLAC(aAudio,aOptions.Bits,aOptions.Tags,aData);
   end;
  end;
  TPasLLMAudioFileFormat.MPEG:begin
   if Quality<=0.0 then begin
    Quality:=PasLLMAudioDefaultMP3BitRate;
   end;
   result:=PasLLMEncodeMP3(aAudio,round(Quality),aOptions.Tags,aData);
  end;
  TPasLLMAudioFileFormat.Vorbis:begin
   if Quality=0.0 then begin
    Quality:=PasLLMAudioDefaultVorbisQuality;
   end;
   result:=PasLLMEncodeVorbis(ReorderVorbisChannels(aAudio,false),Min(Max(Quality,-1.0),10.0),aOptions.Tags,aData);
  end;
  TPasLLMAudioFileFormat.Opus:begin
   if Quality<=0.0 then begin
    Quality:=PasLLMAudioDefaultOpusBitRate;
   end;
   result:=PasLLMEncodeOpus(ReorderVorbisChannels(aAudio,false),round(Quality*1000.0),aOptions.Tags,aData);
  end;
  else begin
  end;
 end;

end;

// Moves aSource to aTarget in one step that replaces aTarget where it exists: rename on POSIX systems, MoveFileEx with
// MOVEFILE_REPLACE_EXISTING on Windows. A file already at aTarget stays untouched where the step fails.
function ReplaceFile(const aSource,aTarget:string):boolean;
begin
 {$ifdef windows}
 result:=MoveFileExW(PWideChar(UnicodeString(aSource)),PWideChar(UnicodeString(aTarget)),
                     MOVEFILE_REPLACE_EXISTING or MOVEFILE_WRITE_THROUGH);
 {$else}
 result:=RenameFile(aSource,aTarget);
 {$endif}
end;

procedure PasLLMSaveAudioFile(const aFileName:string;const aAudio:TPasLLMAudioSamples;const aOptions:TPasLLMAudioEncodeOptions);
var Format:TPasLLMAudioFileFormat;
begin
 Format:=PasLLMAudioOutputFileFormatFromFileName(aFileName);
 if Format=TPasLLMAudioFileFormat.Unknown then begin
  raise EPasLLMAudio.Create('No audio output format for the extension of '+aFileName);
 end;
 PasLLMSaveAudioFileAs(aFileName,Format,aAudio,aOptions);
end;

procedure PasLLMSaveAudioFileAs(const aFileName:string;const aFormat:TPasLLMAudioFileFormat;const aAudio:TPasLLMAudioSamples;
                                const aOptions:TPasLLMAudioEncodeOptions);
var Data:TPasLLMUInt8DynamicArray;
    Stream:TFileStream;
    Temporary:string;
    Identifier:TGUID;
    Index:TPasLLMSizeInt;
begin

 // Non-finite samples would turn into noise or clipping in every format
 for Index:=0 to length(aAudio.Samples)-1 do begin
  if IsNan(aAudio.Samples[Index]) or IsInfinite(aAudio.Samples[Index]) then begin
   raise EPasLLMAudio.Create('Non-finite audio sample');
  end;
 end;
 if not PasLLMEncodeAudio(aAudio,aFormat,aOptions,Data) then begin
  raise EPasLLMAudio.Create('Cannot encode '+PasLLMAudioFileFormatName(aFormat)+' with these settings: '+aFileName);
 end;

 // Through a temporary name beside the file
 if CreateGUID(Identifier)<>0 then begin
  raise EPasLLMAudio.Create('Could not allocate a temporary file name');
 end;
 Temporary:=((aFileName+'.')+GUIDToString(Identifier))+'.tmp';
 try
  Stream:=TFileStream.Create(Temporary,fmCreate);
  try
   if length(Data)>0 then begin
    Stream.WriteBuffer(Data[0],length(Data));
   end;
  finally
   FreeAndNil(Stream);
  end;

  // One atomic step replaces a file already there, which stays as it was where that step fails
  if not ReplaceFile(Temporary,aFileName) then begin
   raise EPasLLMAudio.Create('Could not replace '+aFileName+' by '+Temporary);
  end;
 except
  if FileExists(Temporary) then begin
   SysUtils.DeleteFile(Temporary);
  end;
  raise;
 end;

end;

end.
