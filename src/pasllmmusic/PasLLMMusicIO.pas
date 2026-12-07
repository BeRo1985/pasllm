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
unit PasLLMMusicIO;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Audio.Codec;

function LoadYuE2Latents(const aFile:string):TPasLLMFloatDynamicArray;

// Write channel-major samples in the format of the extension of aFile.
procedure WriteMusicAudio(const aFile:string;const aAudio:TPasLLMFloatDynamicArray;const aChannels,aSampleRate:TPasLLMInt32;
                          const aOptions:TPasLLMAudioEncodeOptions);

// Write channel-major stereo samples as a 16-bit PCM WAVE file.
procedure WriteStereoWAV(const aFile:string;const aAudio:TPasLLMFloatDynamicArray;const aSampleRate:TPasLLMInt32);

// Read an audio file of any supported format as channel-major samples at aSampleRate with one or two channels, more
// channels mixed down to stereo.
function ReadMusicAudio(const aFile:string;const aSampleRate:TPasLLMInt32;out aChannels:TPasLLMInt32):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Classes,Math,FLRE,PasLLM.Audio,PasLLM.Audio.Resample;

// Load the acoustic latent sequence from the reference container.
function LoadYuE2Latents(const aFile:string):TPasLLMFloatDynamicArray;
var Stream:TFileStream;
    Magic:array[0..5] of AnsiChar;
    Major,Minor:TPasLLMUInt8;
    LengthBytes:array[0..3] of TPasLLMUInt8;
    HeaderLength:TPasLLMUInt32;
    Header:AnsiString;
    Captures:TFLRECaptures;
    Frames:TPasLLMInt64;
    Index:TPasLLMSizeInt;

 function MatchField(const aExpression:RawByteString):boolean;
 var Pattern:TFLRE;
 begin
  Pattern:=TFLRE.Create(aExpression,[]);
  try
   result:=Pattern.MatchNext(Header,Captures);
  finally
   FreeAndNil(Pattern);
  end;
 end;

begin

 result:=nil;
 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);

 try

  // NumPy stores dimensions in a small literal header followed by a contiguous payload.
  Stream.ReadBuffer(Magic,SizeOf(Magic));
  Stream.ReadBuffer(Major,SizeOf(Major));
  Stream.ReadBuffer(Minor,SizeOf(Minor));

  if (((ord(Magic[0])<>$93) or (not CompareMem(@Magic[1],PAnsiChar('NUMPY'),5))) or (Minor<>0)) or (not (Major in [1,2,3])) then begin
   raise EReadError.Create('Expected a NumPy latent array');
  end;

  // The header length is a little-endian 16-bit value in version 1 and a 32-bit value from version 2 on.
  FillChar(LengthBytes,SizeOf(LengthBytes),#0);
  if Major=1 then begin
   Stream.ReadBuffer(LengthBytes,2);
  end else begin
   Stream.ReadBuffer(LengthBytes,4);
  end;
  HeaderLength:=((TPasLLMUInt32(LengthBytes[0]) or (TPasLLMUInt32(LengthBytes[1]) shl 8)) or
                 (TPasLLMUInt32(LengthBytes[2]) shl 16)) or
                (TPasLLMUInt32(LengthBytes[3]) shl 24);

  if (HeaderLength=0) or (HeaderLength>65536) then begin
   raise EReadError.Create('Invalid NPY header length');
  end;

  SetLength(Header,HeaderLength);
  Stream.ReadBuffer(Header[1],HeaderLength);

  // Validate shape, byte order and layout before allocating the frame-major tensor.
  if not MatchField('[''"]descr[''"]\s*:\s*[''"]<f4[''"]') then begin
   raise EReadError.Create('Expected little-endian float32 YuE2 latents');
  end;

  if not MatchField('[''"]fortran_order[''"]\s*:\s*False\b') then begin
   raise EReadError.Create('Expected C-order YuE2 latents');
  end;

  if not MatchField('[''"]shape[''"]\s*:\s*\(\s*([0-9]+)\s*,\s*64\s*,?\s*\)') then begin
   raise EReadError.Create('Expected a [frames,64] YuE2 latent array');
  end;

  if not TryStrToInt64(copy(Header,Captures[1].Start,Captures[1].Length),Frames) then begin
   raise EReadError.Create('Invalid YuE2 latent frame count');
  end;

  if ((Frames<1) or (Frames>(high(TPasLLMInt32) div 1920))) or
     ((TPasLLMInt64(Frames)*256)<>(Stream.Size-Stream.Position)) then begin
   raise EReadError.Create('Invalid YuE2 latent payload length');
  end;

  // Decode the input as finite IEEE single-precision values.
  SetLength(result,Frames*64);
  Stream.ReadBuffer(result[0],length(result)*SizeOf(TPasLLMFloat));

  for Index:=0 to length(result)-1 do begin
   {$ifdef ENDIAN_BIG}
   PPasLLMUInt32(@result[Index])^:=LEtoN(PPasLLMUInt32(@result[Index])^);
   {$endif}
   if IsNan(result[Index]) or IsInfinite(result[Index]) then begin
    raise EReadError.Create('Nonfinite YuE2 latent');
   end;
  end;

 finally
  FreeAndNil(Stream);
 end;

end;


// Write channel-major samples in the format of the extension of aFile, through a temporary file in its folder.
procedure WriteMusicAudio(const aFile:string;const aAudio:TPasLLMFloatDynamicArray;const aChannels,aSampleRate:TPasLLMInt32;
                          const aOptions:TPasLLMAudioEncodeOptions);
var Audio:TPasLLMAudioSamples;
begin

 if (aChannels<1) or (length(aAudio)=0) or ((length(aAudio) mod aChannels)<>0) then begin
  raise EWriteError.Create('Expected complete audio channels');
 end;

 Audio.SampleRate:=aSampleRate;
 Audio.Channels:=aChannels;
 Audio.Frames:=length(aAudio) div aChannels;
 Audio.Samples:=aAudio;
 PasLLMSaveAudioFile(aFile,Audio,aOptions);

end;

// Write channel-major stereo samples as a 16-bit PCM WAVE file, whatever the extension of aFile.
procedure WriteStereoWAV(const aFile:string;const aAudio:TPasLLMFloatDynamicArray;const aSampleRate:TPasLLMInt32);
var Audio:TPasLLMAudioSamples;
begin

 if (length(aAudio)=0) or ((length(aAudio) mod 2)<>0) then begin
  raise EWriteError.Create('Expected two complete audio channels');
 end;

 Audio.SampleRate:=aSampleRate;
 Audio.Channels:=2;
 Audio.Frames:=length(aAudio) div 2;
 Audio.Samples:=aAudio;
 PasLLMSaveAudioFileAs(aFile,TPasLLMAudioFileFormat.WAV,Audio,PasLLMAudioDefaultEncodeOptions);

end;

// Read an audio file at aSampleRate with one or two channels.
function ReadMusicAudio(const aFile:string;const aSampleRate:TPasLLMInt32;out aChannels:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Audio:TPasLLMAudioSamples;
    Index:TPasLLMSizeInt;
begin

 Audio:=PasLLMLoadAudioFile(aFile);
 if Audio.Frames=0 then begin
  raise EReadError.Create('No audio in '+aFile);
 end;
 for Index:=0 to length(Audio.Samples)-1 do begin
  if IsNan(Audio.Samples[Index]) or IsInfinite(Audio.Samples[Index]) then begin
   raise EReadError.Create('Non-finite audio sample in '+aFile);
  end;
 end;

 // More than two channels down to stereo, then the rate of the model
 if Audio.Channels>2 then begin
  Audio:=PasLLMAudioRemix(Audio,2);
 end;
 Audio:=PasLLMAudioResample(Audio,aSampleRate);
 aChannels:=Audio.Channels;
 result:=Audio.Samples;

end;

end.
