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
unit PasLLM.Arch.Flux3Image.Layout;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasJSON;

function Flux3SplitLayout(const aText:TPasLLMUTF8String;out aCaption:TPasLLMUTF8String):TPasJSONItemArray;
function Flux3RecognizeLayout(const aRows:TPasJSONItemArray;const aCaption:TPasLLMUTF8String;out aFinished:boolean):boolean;
function Flux3RenderRows(const aItem:TPasJSONItem):TPasLLMUTF8String;
function Flux3Reconcile(const aText:TPasLLMUTF8String;const aLocked:TPasJSONItemArray):TPasLLMUTF8String;

implementation

uses SysUtils,Math,PUCU,PasLLM.SafeTensors;

function Flux3SplitLayout(const aText:TPasLLMUTF8String;out aCaption:TPasLLMUTF8String):TPasJSONItemArray;
var Index:TPasLLMSizeInt;
    Parsed:TPasJSONItem;
begin

 result:=nil;
 aCaption:=PUCUUTF8Trim(aText);
 for Index:=length(aText) downto 1 do begin
  if aText[Index]='[' then begin
   try
    Parsed:=TPasJSON.Parse(copy(aText,Index,length(aText)),[],TPasJSONEncoding.UTF8);
   except
    on EPasJSONSyntaxError do begin
     continue;
    end;
   end;
   if Parsed is TPasJSONItemArray then begin
    result:=TPasJSONItemArray(Parsed);
    aCaption:=PUCUUTF8TrimRight(copy(aText,1,Index-1));
    exit;
   end;
   FreeAndNil(Parsed);
  end;
 end;

end;

function Flux3RenderRows(const aItem:TPasJSONItem):TPasLLMUTF8String;
var Index:TPasLLMInt32;
    ObjectValue:TPasJSONItemObject;
    ArrayValue:TPasJSONItemArray;
begin

 if aItem is TPasJSONItemArray then begin
  ArrayValue:=TPasJSONItemArray(aItem);
  result:='[';
  for Index:=0 to ArrayValue.Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=result+Flux3RenderRows(ArrayValue.Items[Index]);
  end;
  result:=result+']';
 end else if aItem is TPasJSONItemObject then begin
  ObjectValue:=TPasJSONItemObject(aItem);
  result:='{';
  for Index:=0 to ObjectValue.Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=result+TPasLLMSafeTensors.QuoteJSONString(ObjectValue.Keys[Index])+': '+Flux3RenderRows(ObjectValue.Values[Index]);
  end;
  result:=result+'}';
 end else if aItem is TPasJSONItemString then begin
  result:=TPasLLMSafeTensors.QuoteJSONString(TPasJSONItemString(aItem).Value);
 end else begin
  result:=TPasJSON.Stringify(aItem);
 end;

end;

function ValidID(const aID:TPasLLMUTF8String):boolean;
var Index:TPasLLMSizeInt;
begin

 result:=(length(aID)>0) and (aID[1] in ['a'..'z','A'..'Z']);
 if result then begin
  for Index:=2 to length(aID) do begin
   if not (aID[Index] in ['a'..'z','A'..'Z','0'..'9','_']) then begin
    result:=false;
    exit;
   end;
  end;
 end;

end;

function Box(const aRow:TPasJSONItemObject;const aName:string):TPasJSONItemArray;
var Index:TPasLLMInt32;
    Values:array[0..3] of TPasLLMDouble;
    Item:TPasJSONItem;
begin

 result:=nil;
 Item:=aRow.Properties[aName];
 if (not (Item is TPasJSONItemArray)) or (TPasJSONItemArray(Item).Count<>4) then begin
  exit;
 end;
 for Index:=0 to 3 do begin
  if not (TPasJSONItemArray(Item)[Index] is TPasJSONItemNumber) then begin
   exit;
  end;
  Values[Index]:=TPasJSON.GetNumber(TPasJSONItemArray(Item)[Index]);
  if IsNan(Values[Index]) or IsInfinite(Values[Index]) then begin
   exit;
  end;
 end;
 if (Values[0]>=0) and (Values[1]>=0) and (Values[2]>Values[0]) and (Values[3]>Values[1]) and
    (Values[2]<=1000) and (Values[3]<=1000) and (max(Values[2],Values[3])>1.0) then begin
  result:=TPasJSONItemArray(Item);
 end;

end;

function Geometry(const aRow:TPasJSONItemObject):TPasJSONItemArray;
begin
 result:=Box(aRow,'bbox');
 if not assigned(result) then begin
  result:=Box(aRow,'tgt_bbox');
 end;
 if not assigned(result) then begin
  result:=Box(aRow,'src_bbox');
 end;
end;

function Flux3RecognizeLayout(const aRows:TPasJSONItemArray;const aCaption:TPasLLMUTF8String;out aFinished:boolean):boolean;
var Index:TPasLLMInt32;
    Row:TPasJSONItemObject;
    ID:TPasLLMUTF8String;
begin

 result:=assigned(aRows) and (aRows.Count>0);
 aFinished:=result;
 if result then begin
  for Index:=0 to aRows.Count-1 do begin
   if not (aRows[Index] is TPasJSONItemObject) then begin
    aFinished:=false;
    result:=false;
    exit;
   end;
   Row:=TPasJSONItemObject(aRows[Index]);
   ID:=TPasJSON.GetString(Row.Properties['id']);
   if (not ValidID(ID)) or (not assigned(Geometry(Row))) then begin
    aFinished:=false;
    result:=false;
    exit;
   end;
   aFinished:=aFinished and (pos('<'+ID+'>',aCaption)>0);
  end;
 end;

end;

function Overlap(const aFirst,aSecond:TPasJSONItemArray):TPasLLMDouble;
var Index:TPasLLMInt32;
    A,B:array[0..3] of TPasLLMDouble;
    Intersection,Area:TPasLLMDouble;
begin

 for Index:=0 to 3 do begin
  A[Index]:=TPasJSON.GetNumber(aFirst[Index]);
  B[Index]:=TPasJSON.GetNumber(aSecond[Index]);
 end;
 Intersection:=Max(0.0,Min(A[2],B[2])-Max(A[0],B[0]))*Max(0.0,Min(A[3],B[3])-Max(A[1],B[1]));
 Area:=((A[2]-A[0])*(A[3]-A[1]))+((B[2]-B[0])*(B[3]-B[1]))-Intersection;
 result:=Intersection/Area;

end;

function Named(const aList:TPasJSONItemArray;const aID:TPasLLMUTF8String):TPasJSONItemObject;
var Index:TPasLLMInt32;
begin
 result:=nil;
 for Index:=aList.Count-1 downto 0 do begin
  if (aList[Index] is TPasJSONItemObject) and (TPasJSON.GetString(TPasJSONItemObject(aList[Index]).Properties['id'])=aID) then begin
   result:=TPasJSONItemObject(aList[Index]);
   exit;
  end;
 end;
end;

function NewAnnotation(const aRow:TPasJSONItemObject;const aCaption:TPasLLMUTF8String):TPasJSONItemObject;
var ID,Description,Origin:TPasLLMUTF8String;
    Index:TPasLLMSizeInt;
    Bounds,Source,Target:TPasJSONItemArray;

 procedure AddBox(const aName:string;const aValue:TPasJSONItemArray);
 begin
  if assigned(aValue) then begin
   result.Add(aName,aValue.Clone);
  end else begin
   result.Add(aName,TPasJSONItemNull.Create);
  end;
 end;

begin

 result:=nil;
 ID:=TPasJSON.GetString(aRow.Properties['id']);
 Description:=PUCUUTF8Trim(TPasJSON.GetString(aRow.Properties['desc']));
 if (not ValidID(ID)) or (Description='') or (pos('<'+ID+'>',aCaption)=0) then begin
  exit;
 end;

 Bounds:=Box(aRow,'bbox');
 if assigned(Bounds) then begin
  result:=TPasJSONItemObject.Create;
  result.Add('id',TPasJSONItemString.Create(ID));
  result.Add('bbox',Bounds.Clone);
 end else begin
  Origin:=TPasJSON.GetString(aRow.Properties['from']);
  Source:=Box(aRow,'src_bbox');
  Target:=Box(aRow,'tgt_bbox');
  if (Origin<>'target') then begin
   if (copy(Origin,1,10)<>'ref_image_') or (length(Origin)<=10) then begin
    exit;
   end;
   for Index:=11 to length(Origin) do begin
    if not (Origin[Index] in ['0'..'9']) then begin
     exit;
    end;
   end;
  end;
  if ((not assigned(Source)) and assigned(aRow.Properties['src_bbox']) and (not (aRow.Properties['src_bbox'] is TPasJSONItemNull))) or
     ((not assigned(Target)) and assigned(aRow.Properties['tgt_bbox']) and (not (aRow.Properties['tgt_bbox'] is TPasJSONItemNull))) or
     ((not assigned(Source)) and (not assigned(Target))) or ((Origin='target')=assigned(Source)) then begin
   exit;
  end;
  result:=TPasJSONItemObject.Create;
  result.Add('id',TPasJSONItemString.Create(ID));
  result.Add('from',TPasJSONItemString.Create(Origin));
  AddBox('src_bbox',Source);
  AddBox('tgt_bbox',Target);
 end;
 result.Add('desc',TPasJSONItemString.Create(Description));

end;

function Flux3Reconcile(const aText:TPasLLMUTF8String;const aLocked:TPasJSONItemArray):TPasLLMUTF8String;
var Caption,ID,NewID,Description:TPasLLMUTF8String;
    Generated,Output:TPasJSONItemArray;
    Row,Lock,Added:TPasJSONItemObject;
    OldBox,NewBox:TPasJSONItemArray;
    Index,J,K:TPasLLMInt32;
begin

 Generated:=Flux3SplitLayout(aText,Caption);
 if not assigned(Generated) then begin
  Generated:=TPasJSONItemArray.Create;
 end;
 try
  for Index:=0 to aLocked.Count-1 do begin
   Lock:=aLocked[Index] as TPasJSONItemObject;
   ID:=TPasJSON.GetString(Lock.Properties['id']);
   OldBox:=Geometry(Lock);
   if assigned(Named(Generated,ID)) or (not assigned(OldBox)) then begin
    continue;
   end;
   for J:=0 to Generated.Count-1 do begin
    if Generated[J] is TPasJSONItemObject then begin
     Row:=TPasJSONItemObject(Generated[J]);
     NewID:=TPasJSON.GetString(Row.Properties['id']);
     NewBox:=Geometry(Row);
     if ValidID(NewID) and (not assigned(Named(aLocked,NewID))) and assigned(NewBox) and (Overlap(OldBox,NewBox)>=0.9) then begin
      for K:=J to Generated.Count-1 do begin
       if (Generated[K] is TPasJSONItemObject) and (TPasJSON.GetString(TPasJSONItemObject(Generated[K]).Properties['id'])=NewID) then begin
        TPasJSONItemObject(Generated[K]).Properties['id']:=TPasJSONItemString.Create(ID);
       end;
      end;
      Caption:=StringReplace(Caption,'<'+NewID+'>','<'+ID+'>',[rfReplaceAll]);
      break;
     end;
    end;
   end;
  end;

  // Locked identities, provenance and coordinates survive. Valid cited additions follow in model order.
  Output:=aLocked.Clone as TPasJSONItemArray;
  try
   for Index:=0 to Output.Count-1 do begin
    Lock:=TPasJSONItemObject(Output[Index]);
    Row:=Named(Generated,TPasJSON.GetString(Lock.Properties['id']));
    if assigned(Row) then begin
     Description:=PUCUUTF8Trim(TPasJSON.GetString(Row.Properties['desc']));
     if Description<>'' then begin
      if assigned(Lock.Properties['desc']) then begin
       Lock.Properties['desc']:=TPasJSONItemString.Create(Description);
      end else begin
       Lock.Add('desc',TPasJSONItemString.Create(Description));
      end;
     end;
    end;
    if not assigned(Lock.Properties['desc']) then begin
     Lock.Add('desc',TPasJSONItemString.Create(''));
    end;
   end;
   for Index:=0 to Generated.Count-1 do begin
    if Generated[Index] is TPasJSONItemObject then begin
     Row:=TPasJSONItemObject(Generated[Index]);
     if not assigned(Named(Output,TPasJSON.GetString(Row.Properties['id']))) then begin
      Added:=NewAnnotation(Row,Caption);
      if assigned(Added) then begin
       Output.Add(Added);
      end;
     end;
    end;
   end;
   result:=Caption+' '+Flux3RenderRows(Output);
  finally
   FreeAndNil(Output);
  end;
 finally
  FreeAndNil(Generated);
 end;

end;

end.
