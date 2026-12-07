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
unit PasLLM.Image;
{$i PasLLM.inc}

interface

uses SysUtils,PasMP,PasLLM.Types,PasLLM.Backend.GPU;

type EPasLLMImage=class(Exception);

     // Interleaved straight-alpha RGBA8 pixels in top-to-bottom row order.
     TPasLLMImagePixels=record
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      RGBA:TPasLLMUInt8DynamicArray;
      // The same pixels with sixteen bits per channel where the producer keeps more precision, otherwise empty
      RGBA16:TPasLLMUInt16DynamicArray;
      procedure Validate;
      class function FromDecoder(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;
                                 const aChannels:TPasLLMInt32=3;const aTruncate:boolean=false):TPasLLMImagePixels; static;
      function WithHardMask(const aSource:TPasLLMImagePixels;const aMask:TPasLLMUInt8DynamicArray):TPasLLMImagePixels;
     end;

     TPasLLMImageLayers=array of TPasLLMImagePixels;
     TPasLLMImageStage=(TextEncoder,Denoiser,Decoder,ReferenceEncoder,PromptUpsampler,PromptPrefill);
     // Return false to cancel the request. Counts refer to the current stage.
     TPasLLMImageProgress=function(const aStage:TPasLLMImageStage;const aCompleted,aTotal:TPasLLMInt32):boolean of object;

     // A nil backend places that component on the CPU. The caller owns each backend and the pool.
     TPasLLMImageExecution=record
      Pool:TPasMP;
      TextEncoder:TPasLLMBackendGPU;
      Denoiser:TPasLLMBackendGPU;
      Decoder:TPasLLMBackendGPU;
      Progress:TPasLLMImageProgress;
     end;

function PasLLMImageValueCount(const aWidth,aHeight,aChannels,aElementSize:TPasLLMInt32):TPasLLMSizeInt;
procedure PasLLMImageReport(const aProgress:TPasLLMImageProgress;const aStage:TPasLLMImageStage;const aCompleted,aTotal:TPasLLMInt32);

implementation

uses Math;

function PasLLMImageValueCount(const aWidth,aHeight,aChannels,aElementSize:TPasLLMInt32):TPasLLMSizeInt;
var Pixels:TPasLLMInt64;
begin

 if (aWidth<=0) or (aHeight<=0) or (aChannels<=0) or (aElementSize<=0) then begin
  raise EPasLLMImage.Create('Image dimensions must be positive');
 end;

 Pixels:=TPasLLMInt64(aWidth)*aHeight;
 if Pixels>((high(TPasLLMSizeInt) div aElementSize) div aChannels) then begin
  raise EPasLLMImage.Create('Image exceeds the addressable buffer size');
 end;

 result:=TPasLLMSizeInt(Pixels)*aChannels;

end;

procedure PasLLMImageReport(const aProgress:TPasLLMImageProgress;const aStage:TPasLLMImageStage;const aCompleted,aTotal:TPasLLMInt32);
begin
 if assigned(aProgress) then begin
  if not aProgress(aStage,aCompleted,aTotal) then begin
   raise EAbort.Create('Image generation cancelled');
  end;
 end;
end;

procedure TPasLLMImagePixels.Validate;
begin
 if length(RGBA)<>PasLLMImageValueCount(Width,Height,4,1) then begin
  raise EPasLLMImage.Create('RGBA buffer does not match image dimensions');
 end;
 if (length(RGBA16)<>0) and (length(RGBA16)<>length(RGBA)) then begin
  raise EPasLLMImage.Create('RGBA16 buffer does not match image dimensions');
 end;
end;

class function TPasLLMImagePixels.FromDecoder(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight,aChannels:TPasLLMInt32;
                                              const aTruncate:boolean):TPasLLMImagePixels;
var Pixel,Channel,Pixels:TPasLLMSizeInt;
    Value:TPasLLMFloat;
begin

 if ((aChannels<>3) and (aChannels<>4)) or
    (length(aRGB)<>PasLLMImageValueCount(aWidth,aHeight,aChannels,SizeOf(TPasLLMFloat))) then begin
  raise EPasLLMImage.Create('Expected normalized RGB or RGBA decoder output in HWC order');
 end;

 result:=Default(TPasLLMImagePixels);
 result.Width:=aWidth;
 result.Height:=aHeight;
 SetLength(result.RGBA,PasLLMImageValueCount(aWidth,aHeight,4,1));
 SetLength(result.RGBA16,length(result.RGBA));
 Pixels:=length(result.RGBA) div 4;

 // Diffusers rounds to the nearest byte. The original FLUX pipeline truncates to uint8.
 // The sixteen-bit copy rounds the same values to the nearest of 65536 levels.
 for Pixel:=0 to Pixels-1 do begin
  result.RGBA[(Pixel*4)+3]:=255;
  result.RGBA16[(Pixel*4)+3]:=65535;
  for Channel:=0 to aChannels-1 do begin
   Value:=aRGB[(Pixel*aChannels)+Channel];
   if IsNan(Value) or IsInfinite(Value) then begin
    raise EPasLLMImage.Create('Non-finite decoder output');
   end;
   Value:=Max(-1.0,Min(1.0,Value));
   result.RGBA16[(Pixel*4)+Channel]:=TPasLLMUInt16(round((TPasLLMDouble(Value)+1.0)*32767.5));
   if aTruncate then begin
    Value:=(Value+1.0)*127.5;
    result.RGBA[(Pixel*4)+Channel]:=trunc(Value);
   end else begin
    result.RGBA[(Pixel*4)+Channel]:=round((Value+1.0)*127.5);
   end;
  end;
 end;

end;

function TPasLLMImagePixels.WithHardMask(const aSource:TPasLLMImagePixels;const aMask:TPasLLMUInt8DynamicArray):TPasLLMImagePixels;
var Pixel:TPasLLMSizeInt;
    Channel:TPasLLMInt32;
begin

 Validate;
 aSource.Validate;
 if (Width<>aSource.Width) or (Height<>aSource.Height) or (length(aMask)<>(length(RGBA) div 4)) then begin
  raise EPasLLMImage.Create('Source, generated image and mask dimensions must match');
 end;

 result.Width:=Width;
 result.Height:=Height;
 result.RGBA:=copy(RGBA);
 result.RGBA16:=copy(RGBA16);

 // A white pixel grants the model permission to repaint all four channels.
 // The sixteen-bit copy takes the sixteen-bit source where it exists and the widened eight-bit source otherwise.
 for Pixel:=0 to length(aMask)-1 do begin
  case aMask[Pixel] of
   0:begin
    Move(aSource.RGBA[Pixel*4],result.RGBA[Pixel*4],4);
    if length(result.RGBA16)>0 then begin
     if length(aSource.RGBA16)>0 then begin
      Move(aSource.RGBA16[Pixel*4],result.RGBA16[Pixel*4],4*SizeOf(TPasLLMUInt16));
     end else begin
      for Channel:=0 to 3 do begin
       result.RGBA16[(Pixel*4)+Channel]:=TPasLLMUInt16(aSource.RGBA[(Pixel*4)+Channel]*257);
      end;
     end;
    end;
   end;
   255:begin
   end;
   else begin
    raise EPasLLMImage.Create('A hard mask must contain only 0 and 255');
   end;
  end;
 end;

end;

end.
