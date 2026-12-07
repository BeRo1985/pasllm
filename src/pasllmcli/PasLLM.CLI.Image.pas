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

uses SysUtils,Classes,PasLLM.Image,PasLLM.Image.Codec;

procedure AllocateImage(var aImage:TPasLLMLanguageImage;const aWidth,aHeight:TPasLLMInt32);
begin

 if ((aWidth<=0) or (aHeight<=0)) or (Int64(aWidth)*aHeight>(high(TPasLLMSizeInt) div 3)) then begin
  raise EReadError.Create('Invalid RGB image dimensions');
 end;
 aImage.Width:=aWidth;
 aImage.Height:=aHeight;
 SetLength(aImage.RGB,(TPasLLMSizeInt(aWidth)*aHeight)*3);

end;

function PasLLMReadImage(const aFileName:string):TPasLLMLanguageImage;
var Pixels:TPasLLMImagePixels;
    PixelIndex,Offset:TPasLLMSizeInt;
    Channel,Alpha:TPasLLMInt32;
begin

 result:=Default(TPasLLMLanguageImage);
 Pixels:=PasLLMLoadImageFile(aFileName);
 AllocateImage(result,Pixels.Width,Pixels.Height);

 // HF image processors composite transparent input onto white before normalizing RGB.
 Offset:=0;
 for PixelIndex:=0 to (length(Pixels.RGBA) div 4)-1 do begin
  Alpha:=Pixels.RGBA[(PixelIndex*4)+3];
  for Channel:=0 to 2 do begin
   result.RGB[Offset+Channel]:=(((TPasLLMInt32(Pixels.RGBA[(PixelIndex*4)+Channel])*Alpha)+((255-Alpha)*255))+127) div 255;
  end;
  inc(Offset,3);
 end;

end;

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
