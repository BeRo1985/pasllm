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
unit PasLLM.Arch.Flux3Image.Reference;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image;

type TPasLLMFlux3Canvas=record
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      FitWidth:TPasLLMInt32;
      FitHeight:TPasLLMInt32;
      Left:TPasLLMInt32;
      Top:TPasLLMInt32;
     end;

function Flux3ReferenceCanvas(const aImage:TPasLLMImagePixels;const aMultiple:boolean):TPasLLMFlux3Canvas;
function Flux3PrepareReference(const aImage:TPasLLMImagePixels;const aMultiple:boolean):TPasLLMImagePixels;

implementation

uses Math,PasLLM.Image.Resize;

const SinglePixelLimit=4*1024*1024;
      MultiPixelLimit=1024*1024;

function Mirror(const aCoordinate,aSide:TPasLLMInt32;const aSymmetric:boolean):TPasLLMInt32;
var Period:TPasLLMInt32;
begin

 if aSymmetric then begin
  Period:=2*aSide;
 end else begin
  Period:=2*(aSide-1);
 end;
 result:=aCoordinate mod Period;
 if result<0 then begin
  inc(result,Period);
 end;
 if result>=aSide then begin
  result:=Period-result-ord(aSymmetric);
 end;

end;

function Flux3ReferenceCanvas(const aImage:TPasLLMImagePixels;const aMultiple:boolean):TPasLLMFlux3Canvas;
var Scale:TPasLLMDouble;
    Pixels:TPasLLMInt64;
begin

 aImage.Validate;
 Pixels:=TPasLLMInt64(aImage.Width)*aImage.Height;
 if aMultiple then begin
  Scale:=min(1.0,sqrt(MultiPixelLimit/Pixels));
  result.FitWidth:=trunc(aImage.Width*Scale);
  result.FitHeight:=trunc(aImage.Height*Scale);
  result.Width:=(result.FitWidth div 16)*16;
  result.Height:=(result.FitHeight div 16)*16;
  if (result.Width=0) or (result.Height=0) then begin
   raise EPasLLMImage.Create('Each FLUX 3 multi-reference image must span a latent patch');
  end;
  result.Left:=-((result.FitWidth-result.Width) div 2);
  result.Top:=-((result.FitHeight-result.Height) div 2);
 end else begin

  // A single reference keeps its full content on a centred, padded canvas.
  Scale:=min(1.0,min(sqrt(SinglePixelLimit/Pixels),4096.0/max(aImage.Width,aImage.Height)));
  repeat
   result.FitWidth:=max(1,round(aImage.Width*Scale));
   result.FitHeight:=max(1,round(aImage.Height*Scale));
   result.Width:=max(64,min(4096,((result.FitWidth+15) div 16)*16));
   result.Height:=max(64,min(4096,((result.FitHeight+15) div 16)*16));
   if (TPasLLMInt64(result.Width)*result.Height)<=SinglePixelLimit then begin
    break;
   end;
   Scale:=Scale*0.995;
  until false;
  result.Left:=(result.Width-result.FitWidth) div 2;
  result.Top:=(result.Height-result.FitHeight) div 2;

 end;

end;

function Flux3PrepareReference(const aImage:TPasLLMImagePixels;const aMultiple:boolean):TPasLLMImagePixels;
var Canvas:TPasLLMFlux3Canvas;
    X,Y,SourceX,SourceY:TPasLLMInt32;
    Symmetric:boolean;
    Input:TPasLLMImagePixels;
begin

 Canvas:=Flux3ReferenceCanvas(aImage,aMultiple);
 result.Width:=Canvas.Width;
 result.Height:=Canvas.Height;
 Input:=PasLLMImageResize(aImage,Canvas.FitWidth,Canvas.FitHeight,false);
 if (Input.Width=result.Width) and (Input.Height=result.Height) then begin
  result:=Input;
  exit;
 end;

 // Narrow images use symmetric extension including the edge, wider ones reflect without it.
 Symmetric:=min(Canvas.FitWidth,Canvas.FitHeight)<=16;
 SetLength(result.RGBA,PasLLMImageValueCount(result.Width,result.Height,4,1));
 for Y:=0 to result.Height-1 do begin
  SourceY:=Mirror(Y-Canvas.Top,Canvas.FitHeight,Symmetric);
  for X:=0 to result.Width-1 do begin
   SourceX:=Mirror(X-Canvas.Left,Canvas.FitWidth,Symmetric);
   Move(Input.RGBA[((TPasLLMSizeInt(SourceY)*Canvas.FitWidth)+SourceX)*4],result.RGBA[((TPasLLMSizeInt(Y)*result.Width)+X)*4],4);
  end;
 end;

end;

end.
