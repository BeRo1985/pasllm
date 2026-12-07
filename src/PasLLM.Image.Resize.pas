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
unit PasLLM.Image.Resize;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image;

type TPasLLMImageFilter=(Lanczos3,Bilinear);

// Pillow-compatible separable interpolation. RGBA colors are filtered with premultiplied alpha.
function PasLLMImageResize(const aSource:TPasLLMImagePixels;const aWidth,aHeight:TPasLLMInt32;
                           const aKeepAlpha:boolean;const aFilter:TPasLLMImageFilter=TPasLLMImageFilter.Lanczos3):TPasLLMImagePixels;

implementation

uses Math;

const CoefficientBits=22;

type TFilterWeights=record
      First:TPasLLMInt32;
      Coefficients:TPasLLMInt32DynamicArray;
     end;

function Lanczos(const aX:TPasLLMDouble):TPasLLMDouble;
var Angle:TPasLLMDouble;
begin

 if abs(aX)>=3.0 then begin
  result:=0.0;
 end else if aX=0.0 then begin
  result:=1.0;
 end else begin
  Angle:=Pi*aX;
  result:=sin(Angle)*sin(Angle/3.0)*3.0/(Angle*Angle);
 end;

end;

// Pillow quantizes coefficients to fixed point and each axis to bytes.
function ResizeAxis(const aSource:TPasLLMImagePixels;const aSize:TPasLLMInt32;const aHorizontal,aAlpha:boolean;
                    const aFilter:TPasLLMImageFilter):TPasLLMImagePixels;
var Channels,SourceSize,Position,Last,Index,X,Y,Channel:TPasLLMInt32;
    Source,Target,Step:TPasLLMSizeInt;
    Scale,FilterScale,Support,Center,Total,Value:TPasLLMDouble;
    Values:array of TPasLLMDouble;
    Coefficients:array of TFilterWeights;
    Weights:^TFilterWeights;
    Sum:TPasLLMInt64;
begin

 result.Width:=aSource.Width;
 result.Height:=aSource.Height;
 if aHorizontal then begin
  SourceSize:=aSource.Width;
  result.Width:=aSize;
  Step:=4;
 end else begin
  SourceSize:=aSource.Height;
  result.Height:=aSize;
  Step:=TPasLLMSizeInt(4)*aSource.Width;
 end;
 if SourceSize=aSize then begin
  result:=aSource;
  exit;
 end;

 Channels:=3+ord(aAlpha);
 Scale:=SourceSize/aSize;
 FilterScale:=max(1.0,Scale);
 if aFilter=TPasLLMImageFilter.Bilinear then begin
  Support:=FilterScale;
 end else begin
  Support:=3.0*FilterScale;
 end;
 SetLength(Coefficients,aSize);
 for Position:=0 to aSize-1 do begin
  Weights:=@Coefficients[Position];
  Center:=(Position+0.5)*Scale;
  Weights^.First:=max(0,trunc(Center-Support+0.5));
  Last:=min(SourceSize,trunc(Center+Support+0.5));
  SetLength(Values,Last-Weights^.First);
  SetLength(Weights^.Coefficients,length(Values));

  Total:=0.0;
  for Index:=0 to length(Values)-1 do begin
   Value:=((Weights^.First+Index)+0.5-Center)/FilterScale;
   if aFilter=TPasLLMImageFilter.Bilinear then begin
    Values[Index]:=max(0.0,1.0-abs(Value));
   end else begin
    Values[Index]:=Lanczos(Value);
   end;
   Total:=Total+Values[Index];
  end;
  for Index:=0 to length(Values)-1 do begin
   Value:=(Values[Index]/Total)*(1 shl CoefficientBits);
   if Value<0.0 then begin
    Weights^.Coefficients[Index]:=trunc(Value-0.5);
   end else begin
    Weights^.Coefficients[Index]:=trunc(Value+0.5);
   end;
  end;
 end;

 SetLength(result.RGBA,PasLLMImageValueCount(result.Width,result.Height,4,1));
 for Y:=0 to result.Height-1 do begin
  for X:=0 to result.Width-1 do begin
   Target:=((TPasLLMSizeInt(Y)*result.Width)+X)*4;
   if aHorizontal then begin
    Weights:=@Coefficients[X];
    Source:=((TPasLLMSizeInt(Y)*aSource.Width)+Weights^.First)*4;
   end else begin
    Weights:=@Coefficients[Y];
    Source:=((TPasLLMSizeInt(Weights^.First)*aSource.Width)+X)*4;
   end;

   for Channel:=0 to Channels-1 do begin
    Sum:=1 shl (CoefficientBits-1);
    for Index:=0 to length(Weights^.Coefficients)-1 do begin
     Sum:=Sum+(TPasLLMInt64(aSource.RGBA[Source+(Index*Step)+Channel])*Weights^.Coefficients[Index]);
    end;
    result.RGBA[Target+Channel]:=min(255,max(TPasLLMInt64(0),Sum) shr CoefficientBits);
   end;
   if not aAlpha then begin
    result.RGBA[Target+3]:=255;
   end;
  end;
 end;

end;

function PasLLMImageResize(const aSource:TPasLLMImagePixels;const aWidth,aHeight:TPasLLMInt32;
                           const aKeepAlpha:boolean;const aFilter:TPasLLMImageFilter):TPasLLMImagePixels;
var Input:TPasLLMImagePixels;
    Pixel:TPasLLMSizeInt;
    Channel,Alpha,Product:TPasLLMInt32;
begin

 aSource.Validate;
 PasLLMImageValueCount(aWidth,aHeight,4,1);
 if (aWidth=aSource.Width) and (aHeight=aSource.Height) then begin
  result:=aSource;
  exit;
 end;

 // Pillow converts straight RGBA to eight-bit RGBa before the two separable passes.
 Input:=aSource;
 if aKeepAlpha then begin
  Input.RGBA:=copy(aSource.RGBA);
  Pixel:=0;
  while Pixel<length(Input.RGBA) do begin
   Alpha:=Input.RGBA[Pixel+3];
   for Channel:=0 to 2 do begin
    Product:=(Input.RGBA[Pixel+Channel]*Alpha)+128;
    Input.RGBA[Pixel+Channel]:=((Product shr 8)+Product) shr 8;
   end;
   inc(Pixel,4);
  end;
 end;

 Input:=ResizeAxis(Input,aWidth,true,aKeepAlpha,aFilter);
 result:=ResizeAxis(Input,aHeight,false,aKeepAlpha,aFilter);

 if aKeepAlpha then begin
  Pixel:=0;
  while Pixel<length(result.RGBA) do begin
   Alpha:=result.RGBA[Pixel+3];
   if (Alpha>0) and (Alpha<255) then begin
    for Channel:=0 to 2 do begin
     result.RGBA[Pixel+Channel]:=min(255,(result.RGBA[Pixel+Channel]*255) div Alpha);
    end;
   end;
   inc(Pixel,4);
  end;
 end;

end;

end.
