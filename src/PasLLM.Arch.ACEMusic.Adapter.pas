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
unit PasLLM.Arch.ACEMusic.Adapter;
{$i PasLLM.inc}

// Flash LM adapters map pairs of low-rank matrices to physical projections before loop expansion.
interface

uses PasLLM.Types,PasLLM.Arch.ACEMusic.Weights;

// The merge applies to private projection storage and leaves the checkpoint untouched.
procedure FlashLoadAdapter(const aWeights:TPasLLMFlashWeights;const aPath:string;const aScale:TPasLLMFloat);

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.HTDemucs.Matrix;

// Resolve PEFT and slash-separated names before the model repeats its middle layers.
function PhysicalName(const aKey:string;out aSide:char):string;
var Name,Module:string;
    Split,Layer:TPasLLMInt32;

 // Only a leading namespace can qualify the physical projection.
 procedure Strip(const aPrefix:string);
 begin
  if Pos(aPrefix,Name)=1 then begin
   Delete(Name,1,length(aPrefix));
  end;
 end;

begin

 // Slash-separated keys may omit the parent attention or feed-forward module.
 Name:=aKey;
 if Pos('/',Name)>0 then begin
  Strip('layers/');
  Name:=StringReplace(Name,'/','.',[rfReplaceAll]);
  Split:=LastDelimiter('.',Name);
  if (Split<2) or (Split<>length(Name)-1) then begin
   raise EReadError.Create('Invalid Flash adapter key '+aKey);
  end;
  aSide:=Name[Split+1];
  Delete(Name,Split,2);
  Split:=Pos('.',Name);
  Module:=copy(Name,Split+1,MaxInt);
  if Pos('.',Module)=0 then begin
   if (Module='gate_proj') or (Module='up_proj') or (Module='down_proj') then begin
    Insert('mlp.',Name,Split+1);
   end else if (Pos('in_proj',Module)=1) or (Module='out_proj') then begin
    Insert('linear_attn.',Name,Split+1);
   end else begin
    Insert('self_attn.',Name,Split+1);
   end;
  end;
 end else begin

  // PEFT wrappers can nest several namespaces around the physical layer.
  Strip('base_model.model.');
  Strip('diffusion_model.');
  Strip('model.language_model.');
  Strip('language_model.model.');
  Strip('model.');
  if Pos('layers.',Name)<>1 then begin
   raise EReadError.Create('Expected Flash LM adapter '+aKey);
  end;
  Strip('layers.');
  Split:=Pos('.lora_',Name);
  if (Split=0) or (Split+6>length(Name)) then begin
   raise EReadError.Create('Missing LoRA side '+aKey);
  end;
  aSide:=Name[Split+6];
  Module:=copy(Name,Split+7,MaxInt);
  if (Module<>'') and (Module<>'.default') and (Module<>'.weight') and (Module<>'.default.weight') then begin
   raise EReadError.Create('Unsupported LoRA suffix '+aKey);
  end;
  SetLength(Name,Split-1);
 end;

 // The layer number refers to one of the 24 stored layers.
 Split:=Pos('.',Name);
 Layer:=StrToIntDef(copy(Name,1,Split-1),-1);
 Module:=copy(Name,Split+1,MaxInt);
 if ((aSide<>'A') and (aSide<>'B')) or (Layer<0) or (Layer>=24) or
    ((Pos('mlp.',Module)<>1) and (Pos('linear_attn.',Module)<>1) and (Pos('self_attn.',Module)<>1)) then begin
  raise EReadError.Create('Unsupported Flash LoRA projection '+aKey);
 end;
 result:='model.language_model.layers.'+Name+'.weight';
end;

// Each pair contributes a scaled product to one dense projection before BF16 rounding.
procedure FlashLoadAdapter(const aWeights:TPasLLMFlashWeights;const aPath:string;const aScale:TPasLLMFloat);
var Adapter:TPasLLMSafeTensors;
    FileName,ConfigName,Name:string;
    Side:char;
    Pairs:TStringList;
    Item:TPasJSONItem;
    Stream:TFileStream;
    A,B:TPasLLMSafeTensorsTensor;
    Dims:TPasLLMSafeTensorsShape;
    Left,Right,Weights,Update:TPasLLMFloatDynamicArray;
    Row,Col,Rank,Index,Slot:TPasLLMInt32;
    Alpha,Scale,Factor:TPasLLMDouble;
    RS:boolean;
begin

 // An adapter directory can contain either of the two standard weight files.
 FileName:=aPath;
 if DirectoryExists(FileName) then begin
  FileName:=IncludeTrailingPathDelimiter(aPath)+'adapter_model.safetensors';
  if not FileExists(FileName) then begin
   FileName:=IncludeTrailingPathDelimiter(aPath)+'pytorch_lora_weights.safetensors';
  end;
 end;
 if (not SameText(ExtractFileExt(FileName),'.safetensors')) or (not (aScale>0.0)) or (aScale>2.0) then begin
  raise EArgumentException.Create('Expected a local Flash LM adapter and a positive scale up to 2');
 end;

 // Tensor metadata provides the defaults for adapters without a separate configuration.
 Adapter:=TPasLLMSafeTensors.Create;
 Pairs:=nil;
 try
  Adapter.LoadFromFile(TPasLLMUTF8String(FileName));
  if (Adapter.Count=0) or SameText(string(Adapter.GetMetaData('target')),'dit') then begin
   raise EReadError.Create('Expected a nonempty Flash LM adapter');
  end;
  Alpha:=StrToFloat(string(Adapter.GetMetaData('alpha',Adapter.GetMetaData('lora_alpha','-1'))),
                    TFormatSettings.Invariant);
  Scale:=StrToFloat(string(Adapter.GetMetaData('lora_scale','1')),TFormatSettings.Invariant);
  RS:=false;

  // PEFT configuration takes precedence over the checkpoint metadata.
  ConfigName:=ExtractFilePath(FileName)+'adapter_config.json';
  if (ExtractFileName(FileName)='adapter_model.safetensors') and FileExists(ConfigName) then begin
   Stream:=TFileStream.Create(ConfigName,fmOpenRead or fmShareDenyWrite);
   try
    Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
    try
     if not (Item is TPasJSONItemObject) then begin
      raise EReadError.Create('Expected a PEFT adapter configuration');
     end;
     if (TPasJSON.GetString(TPasJSONItemObject(Item).Properties['peft_type'],'LORA')<>'LORA') or
        TPasJSON.GetBoolean(TPasJSONItemObject(Item).Properties['use_dora']) or
        TPasJSON.GetBoolean(TPasJSONItemObject(Item).Properties['fan_in_fan_out']) or
        (TPasJSONItemObject(Item).Properties['modules_to_save'] is TPasJSONItemArray) or
        ((TPasJSONItemObject(Item).Properties['alpha_pattern'] is TPasJSONItemObject) and
         (TPasJSONItemObject(TPasJSONItemObject(Item).Properties['alpha_pattern']).Count>0)) then begin
      raise EReadError.Create('Only linear Flash LM LoRA adapters are supported');
     end;
     Alpha:=TPasJSON.GetNumber(TPasJSONItemObject(Item).Properties['lora_alpha'],Alpha);
     RS:=TPasJSON.GetBoolean(TPasJSONItemObject(Item).Properties['use_rslora']);
    finally
     FreeAndNil(Item);
    end;
   finally
    FreeAndNil(Stream);
   end;
  end;

  // The sorted keys place the two factors for each physical projection next to each other.
  Pairs:=TStringList.Create;
  Pairs.CaseSensitive:=true;
  Pairs.Sorted:=true;
  Pairs.Duplicates:=dupError;
  for Index:=0 to Adapter.Count-1 do begin
   A:=Adapter[Index];
   if (length(A.Shape)<>2) or (A.Shape[0]<=0) or (A.Shape[1]<=0) or
      (not (A.DataType in [TPasLLMSafeTensorsDataType.F32,TPasLLMSafeTensorsDataType.F16,
                           TPasLLMSafeTensorsDataType.BF16])) then begin
    raise EReadError.Create('Expected floating-point LoRA matrices');
   end;
   Name:=PhysicalName(string(A.Name),Side);
   Pairs.AddObject(Name+Side,A);
  end;

  // Each factor has one dimension in common with the base matrix and one with its partner.
  for Slot:=0 to (Pairs.Count div 2)-1 do begin
   Name:=copy(Pairs[Slot*2],1,length(Pairs[Slot*2])-1);
   if (Pairs[Slot*2]<>Name+'A') or (Pairs[(Slot*2)+1]<>Name+'B') then begin
    raise EReadError.Create('Missing Flash LoRA pair '+Name);
   end;
   A:=TPasLLMSafeTensorsTensor(Pairs.Objects[Slot*2]);
   B:=TPasLLMSafeTensorsTensor(Pairs.Objects[(Slot*2)+1]);
   Dims:=aWeights.Shape(Name);
   if (length(Dims)<>2) or (A.Shape[0]<>B.Shape[1]) or (A.Shape[0]>65536) or (A.Shape[1]<>Dims[1]) or
      (B.Shape[0]<>Dims[0]) or (Dims[0]>65536) or (Dims[1]>65536) or (Dims[0]*Dims[1]>high(TPasLLMInt32)) then begin
    raise EReadError.Create('Flash LoRA shape mismatch '+Name);
   end;
   Rank:=A.Shape[0];
   Row:=Dims[0];
   Col:=Dims[1];

   // Rank-stabilized adapters divide alpha by the square root of the rank.
   Factor:=Scale;
   if Alpha<>-1.0 then begin
    if RS then begin
     Factor:=Alpha/sqrt(Rank);
    end else begin
     Factor:=Alpha/Rank;
    end;
   end;
   Factor:=Factor*aScale;
   if (not (Factor>0.0)) or IsInfinite(Factor) then begin
    raise EReadError.Create('Invalid Flash LoRA factor');
   end;

   // The product is accumulated in single precision before the projection is stored.
   Weights:=aWeights.Slice(Name,0,Row*Col);
   Left:=B.ReadAsFloats;
   Right:=A.ReadAsFloats;
   SetLength(Update,Row*Col);
   HTDemucsMultiply(Row,Col,Rank,@Left[0],Rank,@Right[0],Col,@Update[0],Col,false,false);
   for Index:=0 to length(Weights)-1 do begin
    Weights[Index]:=Weights[Index]+(Factor*Update[Index]);
    if IsNan(Weights[Index]) or IsInfinite(Weights[Index]) then begin
     raise EReadError.Create('Non-finite Flash LoRA projection '+Name);
    end;
   end;
   aWeights.StoreProjection(Name,Weights);
  end;

  // A trailing unpaired tensor would otherwise be skipped by integer division.
  if odd(Pairs.Count) then begin
   raise EReadError.Create('Incomplete Flash LoRA pair');
  end;
 finally
  FreeAndNil(Pairs);
  FreeAndNil(Adapter);
 end;

end;

end.
