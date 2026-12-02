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
unit PasLLM.CLI.Image;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

function PasLLMReadImage(const aFileName:string):TPasLLMLanguageImage;
function PasLLMImageMessages(const aCount:TPasLLMSizeInt;const aPrompt,aSystem:TPasLLMUTF8String):TPasJSONItemArray;
function PasLLMMediaMessages(const aKinds:TPasLLMUTF8StringDynamicArray;const aPrompt,aSystem:TPasLLMUTF8String):TPasJSONItemArray;

implementation

uses SysUtils,Classes
     {$ifdef fpc},FPImage,FPReadPNG,FPReadJPEG,FPReadPNM{$endif}
     {$if not defined(fpc) and defined(MSWINDOWS)},Vcl.Graphics,Vcl.Imaging.pngimage,Vcl.Imaging.jpeg{$ifend};

procedure AllocateImage(var aImage:TPasLLMLanguageImage;const aWidth,aHeight:TPasLLMInt32);
begin

 if ((aWidth<=0) or (aHeight<=0)) or (Int64(aWidth)*aHeight>(high(TPasLLMSizeInt) div 3)) then begin
  raise EReadError.Create('Invalid RGB image dimensions');
 end;
 aImage.Width:=aWidth;
 aImage.Height:=aHeight;
 SetLength(aImage.RGB,(TPasLLMSizeInt(aWidth)*aHeight)*3);

end;

{$ifdef fpc}
function PasLLMReadImage(const aFileName:string):TPasLLMLanguageImage;
var Bitmap:TFPCompactImgRGBA8Bit;
    Pixel:TFPColor;
    X,Y,Alpha:TPasLLMInt32;
    Offset:TPasLLMSizeInt;

 function OverWhite(const aChannel:word):byte;
 begin
  result:=(((TPasLLMInt32(aChannel shr 8)*Alpha)+((255-Alpha)*255))+127) div 255;
 end;

begin

 result:=Default(TPasLLMLanguageImage);
 Bitmap:=TFPCompactImgRGBA8Bit.Create(0,0);
 try

  if not Bitmap.LoadFromFile(aFileName) then begin
   raise EReadError.Create('Unable to decode image '+aFileName);
  end;
  AllocateImage(result,Bitmap.Width,Bitmap.Height);

  // HF image processors composite transparent input onto white before normalizing RGB.
  Offset:=0;
  for Y:=0 to Bitmap.Height-1 do begin
   for X:=0 to Bitmap.Width-1 do begin
    Pixel:=Bitmap.Colors[X,Y];
    Alpha:=Pixel.Alpha shr 8;
    result.RGB[Offset]:=OverWhite(Pixel.Red);
    result.RGB[Offset+1]:=OverWhite(Pixel.Green);
    result.RGB[Offset+2]:=OverWhite(Pixel.Blue);
    inc(Offset,3);
   end;
  end;

 finally
  FreeAndNil(Bitmap);
 end;

end;
{$else}
function ReadPPM(const aFileName:string):TPasLLMLanguageImage;
var Stream:TFileStream;
    Width,Height:integer;
    Separator:byte;

 function HeaderToken:string;
 var C:byte;
 begin

  result:='';
  repeat
   Stream.ReadBuffer(C,1);
   if C=ord('#') then begin
    repeat
     Stream.ReadBuffer(C,1);
    until C in [10,13];
   end;
  until C>32;

  repeat
   if length(result)>=16 then begin
    raise EReadError.Create('Invalid PPM header');
   end;
   result:=result+char(C);
   Stream.ReadBuffer(C,1);
  until C<=32;
  Separator:=C;

 end;

begin

 result:=Default(TPasLLMLanguageImage);
 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  if HeaderToken<>'P6' then begin
   raise EReadError.Create('Expected a binary P6 PPM image');
  end;
  Width:=StrToInt(HeaderToken);
  Height:=StrToInt(HeaderToken);
  if StrToInt(HeaderToken)<>255 then begin
   raise EReadError.Create('Expected 8-bit PPM samples');
  end;

  AllocateImage(result,Width,Height);
  if (Separator=13) and ((Stream.Size-Stream.Position)=length(result.RGB)+1) then begin
   Stream.ReadBuffer(Separator,1);
   if Separator<>10 then begin
    raise EReadError.Create('Invalid PPM line ending');
   end;
  end;
  Stream.ReadBuffer(result.RGB[0],length(result.RGB));
 finally
  FreeAndNil(Stream);
 end;

end;

function PasLLMReadImage(const aFileName:string):TPasLLMLanguageImage;
{$ifdef MSWINDOWS}
var Picture:TPicture;
    Bitmap:TBitmap;
    Row:PByte;
    Offset:TPasLLMSizeInt;
    X,Y:integer;
{$endif}
begin

 result:=Default(TPasLLMLanguageImage);
 if SameText(ExtractFileExt(aFileName),'.ppm') or SameText(ExtractFileExt(aFileName),'.pnm') then begin
  exit(ReadPPM(aFileName));
 end;

 {$ifdef MSWINDOWS}
 Picture:=TPicture.Create;
 Bitmap:=nil;
 try
  Picture.LoadFromFile(aFileName);
  AllocateImage(result,Picture.Width,Picture.Height);

  Bitmap:=TBitmap.Create;
  Bitmap.PixelFormat:=pf24bit;
  Bitmap.SetSize(Picture.Width,Picture.Height);
  Bitmap.Canvas.Brush.Color:=clWhite;
  Bitmap.Canvas.FillRect(Bitmap.Canvas.ClipRect);
  Bitmap.Canvas.Draw(0,0,Picture.Graphic);

  Offset:=0;
  for Y:=0 to Bitmap.Height-1 do begin
   Row:=Bitmap.ScanLine[Y];
   for X:=0 to Bitmap.Width-1 do begin
    result.RGB[Offset]:=PByte(NativeUInt(Row)+2)^;
    result.RGB[Offset+1]:=PByte(NativeUInt(Row)+1)^;
    result.RGB[Offset+2]:=Row^;
    inc(Row,3);
    inc(Offset,3);
   end;
  end;

 finally
  FreeAndNil(Bitmap);
  FreeAndNil(Picture);
 end;
 {$else}
 raise EReadError.Create('Use an 8-bit P6 PPM image on this Delphi target');
 {$endif}

end;
{$endif}

function PasLLMImageMessages(const aCount:TPasLLMSizeInt;const aPrompt,aSystem:TPasLLMUTF8String):TPasJSONItemArray;
var Kinds:TPasLLMUTF8StringDynamicArray;
    Index:TPasLLMSizeInt;
begin
 SetLength(Kinds,aCount);
 for Index:=0 to aCount-1 do begin
  Kinds[Index]:='image';
 end;
 result:=PasLLMMediaMessages(Kinds,aPrompt,aSystem);
end;

function PasLLMMediaMessages(const aKinds:TPasLLMUTF8StringDynamicArray;const aPrompt,aSystem:TPasLLMUTF8String):TPasJSONItemArray;
var Message,Part:TPasJSONItemObject;
    Content:TPasJSONItemArray;
    Index:TPasLLMSizeInt;
begin

 result:=TPasJSONItemArray.Create;
 try

  if length(aSystem)>0 then begin
   Message:=TPasJSONItemObject.Create;
   result.Add(Message);
   Message.Add('role',TPasJSONItemString.Create('system'));
   Message.Add('content',TPasJSONItemString.Create(aSystem));
  end;

  Message:=TPasJSONItemObject.Create;
  result.Add(Message);
  Message.Add('role',TPasJSONItemString.Create('user'));
  Content:=TPasJSONItemArray.Create;
  Message.Add('content',Content);
  for Index:=0 to length(aKinds)-1 do begin
   Part:=TPasJSONItemObject.Create;
   Content.Add(Part);
   Part.Add('type',TPasJSONItemString.Create(aKinds[Index]));
  end;

  if length(aPrompt)>0 then begin
   Part:=TPasJSONItemObject.Create;
   Content.Add(Part);
   Part.Add('type',TPasJSONItemString.Create('text'));
   Part.Add('text',TPasJSONItemString.Create(aPrompt));
  end;

 except
  FreeAndNil(result);
  raise;
 end;

end;


end.
