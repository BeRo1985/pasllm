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
unit PasLLM.ChatTemplate.JSON;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasJSON;

function PasLLMChatQuote(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
function PasLLMChatJSON(const aItem:TPasJSONItem):TPasLLMUTF8String;

implementation

// Transformers' tojson filter keeps UTF-8 bytes and escapes the JSON control characters.
function PasLLMChatQuote(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
const Digits='0123456789abcdef';
var Index,Start:TPasLLMSizeInt;
    Escaped:TPasLLMUTF8String;
    Code:TPasLLMUInt8;
begin

 result:='"';
 Start:=1;
 for Index:=1 to length(aText) do begin
  Code:=ord(aText[Index]);
  case Code of
   8:begin
    Escaped:='\b';
   end;
   9:begin
    Escaped:='\t';
   end;
   10:begin
    Escaped:='\n';
   end;
   12:begin
    Escaped:='\f';
   end;
   13:begin
    Escaped:='\r';
   end;
   0..7,11,14..31:begin
    Escaped:=('\u00'+Digits[(Code shr 4)+1])+Digits[(Code and $f)+1];
   end;
   34,92:begin
    Escaped:='\'+aText[Index];
   end;
   else begin
    continue;
   end;
  end;
  result:=(result+copy(aText,Start,Index-Start))+Escaped;
  Start:=Index+1;
 end;

 result:=(result+copy(aText,Start,MaxInt))+'"';

end;

// Keep insertion order and the default comma and colon spacing of Python json.dumps.
function PasLLMChatJSON(const aItem:TPasJSONItem):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
    Values:TPasJSONItemArray;
    ObjectValue:TPasJSONItemObject;
begin
 if aItem is TPasJSONItemArray then begin
  Values:=TPasJSONItemArray(aItem);
  result:='[';
  for Index:=0 to Values.Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=result+PasLLMChatJSON(Values.Items[Index]);
  end;
  result:=result+']';
 end else if aItem is TPasJSONItemObject then begin
  ObjectValue:=TPasJSONItemObject(aItem);
  result:='{';
  for Index:=0 to ObjectValue.Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=((result+PasLLMChatQuote(ObjectValue.Keys[Index]))+': ')+PasLLMChatJSON(ObjectValue.Values[Index]);
  end;
  result:=result+'}';
 end else if aItem is TPasJSONItemString then begin
  result:=PasLLMChatQuote(TPasJSONItemString(aItem).Value);
 end else if assigned(aItem) then begin
  result:=TPasJSON.Stringify(aItem);
 end else begin
  result:='null';
 end;
end;

end.
