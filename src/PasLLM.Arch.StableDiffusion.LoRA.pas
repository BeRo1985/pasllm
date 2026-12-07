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
unit PasLLM.Arch.StableDiffusion.LoRA;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Collections,PasLLM.SafeTensors;

type TPasLLMImageLoRAPair=record
      Down,Up:TPasLLMSafeTensorsTensor;
      Scale:TPasLLMFloat;
      Used:boolean;
     end;
     PPasLLMImageLoRAPair=^TPasLLMImageLoRAPair;

     { TPasLLMStableDiffusionLoRA }
     TPasLLMStableDiffusionLoRA=class
      private
       fWeights:TPasLLMSafeTensors;
       fTargets:array of TPasLLMImageLoRAPair;
       fKeys:TPasLLMStringHashMap<TPasLLMInt32>;
       fKohya:boolean;
      public
       constructor Create(const aFile:string;const aStrength:TPasLLMFloat);
       destructor Destroy; override;
       function Resolve(const aComponent,aModule:string;const aLayers,aOut,aIn,aKernel:TPasLLMInt32):PPasLLMImageLoRAPair;
       procedure CheckTargets;
     end;

implementation

uses SysUtils,Math,PasLLM.Arch.StableDiffusion.Original;

constructor TPasLLMStableDiffusionLoRA.Create(const aFile:string;const aStrength:TPasLLMFloat);
var Index,Count,Recognized:TPasLLMInt32;
    Name,Module,UpName:string;
    Entry:PPasLLMImageLoRAPair;
    Alpha:TPasLLMSafeTensorsTensor;
    Values:TPasLLMFloatDynamicArray;

 function RemoveSuffix(const aName,aSuffix:string;out aBase:string):boolean;
 begin
  result:=copy(aName,length(aName)-length(aSuffix)+1,length(aSuffix))=aSuffix;
  if result then begin
   aBase:=copy(aName,1,length(aName)-length(aSuffix));
  end;
 end;

begin

 inherited Create;

 if IsNan(aStrength) or IsInfinite(aStrength) then begin
  raise EArgumentException.Create('Invalid image LoRA strength');
 end;

 fWeights:=TPasLLMSafeTensors.Create;
 fWeights.LoadFromFile(aFile);
 fKeys:=TPasLLMStringHashMap<TPasLLMInt32>.Create(-1);
 SetLength(fTargets,fWeights.Count div 2);
 Count:=0;
 Recognized:=0;

 for Index:=0 to fWeights.Count-1 do begin
  Name:=fWeights[Index].Name;
  if RemoveSuffix(Name,'.lora_down.weight',Module) then begin
   UpName:=Module+'.lora_up.weight';
   fKohya:=true;
  end else if RemoveSuffix(Name,'.lora_A.weight',Module) then begin
   UpName:=Module+'.lora_B.weight';
  end else begin
   continue;
  end;

  if Count>=length(fTargets) then begin
   raise EConvertError.Create('Incomplete image LoRA '+Module);
  end;
  Entry:=@fTargets[Count];
  Entry^.Down:=fWeights[Index];
  Entry^.Up:=fWeights.Find(UpName);
  if (not assigned(Entry^.Up)) or (not (length(Entry^.Down.Shape) in [2,4])) or
     (not (length(Entry^.Up.Shape) in [2,4])) or (Entry^.Down.Shape[0]<=0) or
     (Entry^.Down.Shape[0]>high(TPasLLMInt32)) or (Entry^.Down.Shape[0]<>Entry^.Up.Shape[1]) or
     (not (Entry^.Down.DataType in [TPasLLMSafeTensorsDataType.F32,TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.BF16])) or
     (not (Entry^.Up.DataType in [TPasLLMSafeTensorsDataType.F32,TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.BF16])) then begin
   raise EConvertError.Create('Invalid image LoRA factor pair '+Module);
  end;

  Entry^.Scale:=aStrength;
  inc(Recognized,2);
  Alpha:=fWeights.Find(Module+'.alpha');
  if assigned(Alpha) then begin
   Values:=Alpha.ReadAsFloats;
   if (length(Values)<>1) or IsNan(Values[0]) or IsInfinite(Values[0]) then begin
    raise EConvertError.Create('Invalid image LoRA alpha '+Module);
   end;
   Entry^.Scale:=aStrength*(Values[0]/Entry^.Down.Shape[0]);
   inc(Recognized);
  end;

  fKeys.Add(Module,Count);
  inc(Count);
 end;

 if (Count=0) or (Recognized<>fWeights.Count) then begin
  raise EConvertError.Create('Expected a complete Diffusers PEFT or Kohya LoRA SafeTensors file');
 end;
 SetLength(fTargets,Count);

end;

destructor TPasLLMStableDiffusionLoRA.Destroy;
begin

 FreeAndNil(fKeys);
 FreeAndNil(fWeights);

 inherited Destroy;

end;

function TPasLLMStableDiffusionLoRA.Resolve(const aComponent,aModule:string;const aLayers,aOut,aIn,aKernel:TPasLLMInt32):PPasLLMImageLoRAPair;
var Index:TPasLLMInt32;
    Prefix,Flat,Alias:string;
    Match:boolean;
begin

 result:=nil;
 Match:=fKeys.TryGet(aComponent+'.'+aModule,Index);
 if fKohya and (not Match) then begin
  Flat:=StringReplace(aModule,'.','_',[rfReplaceAll]);
  if aComponent='unet' then begin
   Prefix:='lora_unet_';
  end else if aComponent='text_encoder_2' then begin
   Prefix:='lora_te2_';
  end else begin
   Prefix:='lora_te1_';
  end;
  Match:=fKeys.TryGet(Prefix+Flat,Index);
  if (not Match) and (aComponent='text_encoder') then begin
   Match:=fKeys.TryGet('lora_te_'+Flat,Index);
  end;
  if (not Match) and (aComponent='unet') and (pos('.attentions.',aModule)>0) then begin
   Alias:=StringReplace(PasLLMOriginalUNetName(aModule,aLayers),'.','_',[rfReplaceAll]);
   Match:=fKeys.TryGet('lora_unet_'+Alias,Index);
  end;
 end;

 if Match then begin
  result:=@fTargets[Index];
  if (result^.Down.Shape[1]<>aIn) or (result^.Up.Shape[0]<>aOut) or
     ((length(result^.Down.Shape)=2) and (aKernel<>1)) or
     ((length(result^.Down.Shape)=4) and ((result^.Down.Shape[2]<>aKernel) or (result^.Down.Shape[3]<>aKernel))) or
     ((length(result^.Up.Shape)=4) and ((result^.Up.Shape[2]<>1) or (result^.Up.Shape[3]<>1))) then begin
   raise EConvertError.Create('LoRA projection shape differs from '+aComponent+'.'+aModule);
  end;
  result^.Used:=true;
 end;

end;

procedure TPasLLMStableDiffusionLoRA.CheckTargets;
var Index:TPasLLMInt32;
begin

 for Index:=0 to high(fTargets) do begin
  if not fTargets[Index].Used then begin
   raise EConvertError.Create('LoRA target is absent from the model: '+fTargets[Index].Down.Name);
  end;
 end;

end;

end.
