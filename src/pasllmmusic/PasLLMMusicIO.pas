(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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

uses PasLLM.Types;

function LoadYuE2Latents(const aFile:string):TPasLLMFloatDynamicArray;
procedure WriteStereoWAV(const aFile:string;const aAudio:TPasLLMFloatDynamicArray;const aSampleRate:TPasLLMInt32);

implementation

uses SysUtils,Classes,Math,FLRE,FPWavWriter;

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


// Write interleaved stereo samples as a PCM WAVE file.
procedure WriteStereoWAV(const aFile:string;const aAudio:TPasLLMFloatDynamicArray;const aSampleRate:TPasLLMInt32);
var Writer:TWavWriter;
    PCM:array[0..8191] of TPasLLMInt16;
    Frames,First,Count,Index,Channel:TPasLLMInt32;
    Value:TPasLLMFloat;
    ID:TGUID;
    Temporary:string;
begin

 Frames:=length(aAudio) div 2;

 if (Frames=0) or ((length(aAudio) mod 2)<>0) then begin
  raise EWriteError.Create('Expected two complete audio channels');
 end;

 // Finalize the RIFF header before publishing the new file in the output directory.
 if CreateGUID(ID)<>0 then begin
  raise EWriteError.Create('Could not allocate a temporary WAV name');
 end;

 Temporary:=((aFile+'.')+GUIDToString(ID))+'.tmp';

 try

  Writer:=TWavWriter.Create;

  try

   Writer.fmt.Channels:=2;
   Writer.fmt.SampleRate:=aSampleRate;
   Writer.fmt.BitsPerSample:=16;
   Writer.fmt.BlockAlign:=4;
   Writer.fmt.ByteRate:=aSampleRate*4;

   if not Writer.StoreToFile(Temporary) then begin
    raise EWriteError.Create('Could not open '+Temporary);
   end;

   // Interleave the planar VAE output in bounded blocks of signed PCM samples.
   First:=0;

   while First<Frames do begin

    Count:=min(Frames-First,length(PCM) div 2);

    for Index:=0 to Count-1 do begin
     for Channel:=0 to 1 do begin

      Value:=aAudio[((Channel*Frames)+First)+Index];

      if IsNan(Value) or IsInfinite(Value) then begin
       raise EWriteError.Create('Non-finite sample in VAE output');
      end;

      PCM[(Index*2)+Channel]:=NtoLE(TPasLLMInt16(EnsureRange(round(Value*32768),-32768,32767)));

     end;
    end;

    if Writer.WriteBuf(PCM,Count*4)<>(Count*4) then begin
     raise EWriteError.Create('Incomplete WAV write');
    end;

    inc(First,Count);

   end;

  finally
   FreeAndNil(Writer);
  end;

  if not RenameFile(Temporary,aFile) then begin
   raise EWriteError.Create('Could not install WAV file '+aFile);
  end;

 finally
  if FileExists(Temporary) then begin
   DeleteFile(Temporary);
  end;
 end;

end;

end.
