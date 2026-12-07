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
unit PasLLM.LoRA;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasLLM.Types,PasLLM.Collections,PasLLM.SafeTensors,
     PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Turbo.Sampler;

type TPasLLMAdapterMatrix=record
      Rows:TPasLLMInt32;
      Columns:TPasLLMInt32;
      Data:TPasLLMFloatDynamicArray;
     end;

     TPasLLMAdapterPair=record
      Left:TPasLLMAdapterMatrix;
      Right:TPasLLMAdapterMatrix;
      Scale:TPasLLMFloat;
     end;
     PPasLLMAdapterPair=^TPasLLMAdapterPair;
     TPasLLMAdapterPairs=array of TPasLLMAdapterPair;

     // Low-rank adapter weights and projection mappings for the diffusion decoder.
     { TPasLLMDiTAdapter }
     TPasLLMDiTAdapter=class
      private
       fIndices:TPasLLMStringHashMap<TPasLLMInt32>;
       fPairs:TPasLLMAdapterPairs;
       fKronecker:boolean;
      public
       constructor Create(const aDirectory:string;const aCheckpoint:TPasLLMSafeTensorsCheckpoint;
                          const aDepth:TPasLLMInt32;const aMultiplier:TPasLLMFloat;const aTrace:TPasLLMTurboTrace=nil);
       destructor Destroy; override;
       function Apply(const aOps:TPasLLMCondLayers;const aName:string;const aInput,aBase:TPasLLMCondTensor):TPasLLMCondTensor;
     end;

implementation

uses Math,PasJSON;

// Prepare the matrix values in the layout required for projection.
function Matrix(const aFile:TPasLLMSafeTensors;const aName:string):TPasLLMAdapterMatrix;
var Tensor:TPasLLMSafeTensorsTensor;
begin
 Tensor:=aFile.Find(aName);
 if (((((not assigned(Tensor)) or (length(Tensor.Shape)<>2)) or (Tensor.Shape[0]<1)) or (Tensor.Shape[1]<1)) or
    (Tensor.Shape[0]>High(TPasLLMInt32))) or (Tensor.Shape[1]>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid adapter matrix '+aName);
 end;
 result.Rows:=Tensor.Shape[0];
 result.Columns:=Tensor.Shape[1];
 result.Data:=Tensor.ReadAsFloats;
end;

// Reconstruct a decomposed LyCORIS factor once at load time.
function Factor(const aFile:TPasLLMSafeTensors;const aName:string;var aRank:TPasLLMInt32):TPasLLMAdapterMatrix;
var Left,Right:TPasLLMAdapterMatrix;
    Row,Column,Inner:TPasLLMInt32;
    Sum:TPasLLMFloat;
begin

 if assigned(aFile.Find(aName)) then begin
  result:=Matrix(aFile,aName);
  exit;
 end;

 Left:=Matrix(aFile,aName+'_a');
 Right:=Matrix(aFile,aName+'_b');

 if (Left.Columns<>Right.Rows) or ((aRank<>0) and (aRank<>Left.Columns)) then begin
  raise EArgumentException.Create('Incompatible LoKr factor ranks '+aName);
 end;

 aRank:=Left.Columns;
 result.Rows:=Left.Rows;
 result.Columns:=Right.Columns;
 SetLength(result.Data,CondCount(result.Rows,result.Columns));

 // Each cell is the inner product of the two stored low-rank factors.
 for Row:=0 to result.Rows-1 do begin
  for Column:=0 to result.Columns-1 do begin

   Sum:=0;

   for Inner:=0 to aRank-1 do begin
    Sum:=Sum+(Left.Data[(Row*aRank)+Inner]*Right.Data[(Inner*Right.Columns)+Column]);
   end;

   result.Data[(Row*result.Columns)+Column]:=Sum;

  end;
 end;

end;

{ TPasLLMDiTAdapter }

// Load the adapter projections and validate their scaling factor.
constructor TPasLLMDiTAdapter.Create(const aDirectory:string;const aCheckpoint:TPasLLMSafeTensorsCheckpoint;
                                      const aDepth:TPasLLMInt32;const aMultiplier:TPasLLMFloat;const aTrace:TPasLLMTurboTrace);
// Names of the attention modules and their adapter projection targets.
const AttentionKindCount=2;
      Attention:array[0..AttentionKindCount-1] of string=
       (
        'self_attn',
        'cross_attn'
       );
      ProjectionCount=4;
      Projections:array[0..ProjectionCount-1] of string=
       (
        'q_proj',
        'k_proj',
        'v_proj',
        'o_proj'
       );
var Weights:TPasLLMSafeTensors;
    Stream:TFileStream;
    Config:TPasJSONItemObject;
    Tensor,Base:TPasLLMSafeTensorsTensor;
    Prefix,Path,Name:string;
    Layer,Part,Projection,Index,Count,Rank:TPasLLMInt32;
    Pair:PPasLLMAdapterPair;
    Alpha:TPasLLMFloat;
    Values:TPasLLMFloatDynamicArray;
    ScaledRank:boolean;
begin

 inherited Create;

 if IsNan(aMultiplier) or IsInfinite(aMultiplier) then begin
  raise EArgumentException.Create('Invalid adapter multiplier');
 end;

 fIndices:=TPasLLMStringHashMap<TPasLLMInt32>.Create(-1);
 Path:=IncludeTrailingPathDelimiter(aDirectory);
 fKronecker:=not FileExists(Path+'adapter_model.safetensors');
 Weights:=TPasLLMSafeTensors.Create;
 Config:=nil;

 try

  // Read the adapter convention before resolving its projections against the original model.
  Alpha:=1;
  ScaledRank:=false;

  if fKronecker then begin
   Weights.LoadFromFile(Path+'lokr_weights.safetensors');
  end else begin

   Weights.LoadFromFile(Path+'adapter_model.safetensors');
   Stream:=TFileStream.Create(Path+'adapter_config.json',fmOpenRead or fmShareDenyWrite);

   try
    Config:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8) as TPasJSONItemObject;
   finally
    Stream.Free;
   end;

   if ((TPasJSON.GetString(Config.Properties['peft_type'])<>'LORA') or
      TPasJSON.GetBoolean(Config.Properties['use_dora'],false)) or TPasJSON.GetBoolean(Config.Properties['fan_in_fan_out'],false) then begin
    raise EArgumentException.Create('Unsupported PEFT linear adapter configuration');
   end;

   Alpha:=TPasJSON.GetNumber(Config.Properties['lora_alpha']);
   ScaledRank:=TPasJSON.GetBoolean(Config.Properties['use_rslora'],false);

  end;

  // The public targets are the attention projections of each decoder block.
  Count:=0;
  SetLength(fPairs,aDepth*8);

  for Layer:=0 to aDepth-1 do begin
   for Part:=0 to 1 do begin
    for Projection:=0 to 3 do begin

     Name:=(((('layers.'+IntToStr(Layer))+'.')+Attention[Part])+'.')+Projections[Projection];
     Pair:=@fPairs[Count];

     if fKronecker then begin

      Prefix:=('lycoris_'+StringReplace(Name,'.','_',[rfReplaceAll]))+'.';
      Tensor:=Weights.Find(Prefix+'alpha');

      if not assigned(Tensor) then begin
       continue;
      end;

      Values:=Tensor.ReadAsFloats;

      if length(Values)<>1 then begin
       raise EArgumentException.Create('Invalid LoKr alpha '+Name);
      end;

      Rank:=0;
      Pair^.Left:=Factor(Weights,Prefix+'lokr_w1',Rank);
      Pair^.Right:=Factor(Weights,Prefix+'lokr_w2',Rank);
      Pair^.Scale:=aMultiplier;

      if Rank>0 then begin
       Pair^.Scale:=aMultiplier*(Values[0]/Rank);
      end;

     end else begin

      Prefix:=('base_model.model.'+Name)+'.';

      if (not assigned(Weights.Find(Prefix+'lora_A.weight'))) and (not assigned(Weights.Find(Prefix+'lora_B.weight'))) then begin
       continue;
      end;

      Pair^.Left:=Matrix(Weights,Prefix+'lora_A.weight');
      Pair^.Right:=Matrix(Weights,Prefix+'lora_B.weight');
      Rank:=Pair^.Left.Rows;

      if Pair^.Right.Columns<>Rank then begin
       raise EArgumentException.Create('Invalid PEFT rank '+Name);
      end;

      if ScaledRank then begin
       Pair^.Scale:=aMultiplier*(Alpha/sqrt(Rank));
      end else begin
       Pair^.Scale:=aMultiplier*(Alpha/Rank);
      end;

     end;

     // Check dimensions now so loading a bad replacement leaves the active adapter intact.
     Name:='decoder.'+Name;
     Base:=aCheckpoint.Find(Name+'.weight');

     if (not assigned(Base)) or (length(Base.Shape)<>2) then begin
      raise EArgumentException.Create('Missing adapter target '+Name);
     end;

     if fKronecker then begin
      if (Base.Shape[0]<>(TPasLLMInt64(Pair^.Left.Rows)*Pair^.Right.Rows)) or
         (Base.Shape[1]<>(TPasLLMInt64(Pair^.Left.Columns)*Pair^.Right.Columns)) then begin
       raise EArgumentException.Create('Incompatible LoKr target '+Name);
      end;
     end else if (Base.Shape[0]<>Pair^.Right.Rows) or (Base.Shape[1]<>Pair^.Left.Columns) then begin
      raise EArgumentException.Create('Incompatible PEFT target '+Name);
     end;

     fIndices.Add(Name,Count);
     inc(Count);

    end;
   end;
  end;

  if Count=0 then begin
   raise EArgumentException.Create('Adapter contains no matching decoder attention projections');
  end;

  SetLength(fPairs,Count);

  // Report the tensors from the same opened file used to build the active adapter.
  if assigned(aTrace) then begin
   for Index:=0 to Weights.Count-1 do begin
    Tensor:=Weights[Index];
    aTrace(Tensor.Name,Tensor.Shape,Tensor.ReadAsFloats);
   end;
  end;

 finally
  FreeAndNil(Config);
  FreeAndNil(Weights);
 end;

end;

destructor TPasLLMDiTAdapter.Destroy;
begin
 FreeAndNil(fIndices);
 inherited Destroy;
end;

// Apply the loaded low-rank adapter to the projected activations.
function TPasLLMDiTAdapter.Apply(const aOps:TPasLLMCondLayers;const aName:string;const aInput,aBase:TPasLLMCondTensor):TPasLLMCondTensor;
var Index,Row,Column,LeftOffset,RightOffset:TPasLLMInt32;
    Pair:PPasLLMAdapterPair;
    Dense:TPasLLMFloatDynamicArray;
    Delta:TPasLLMCondTensor;
begin

 result:=aBase;

 if not fIndices.TryGet(aName,Index) then begin
  exit;
 end;

 Pair:=@fPairs[Index];

 if Pair^.Scale=0 then begin
  exit;
 end;

 // Form the Kronecker product in checkpoint row order. PEFT applies its two small projections directly.
 if fKronecker then begin

  SetLength(Dense,CondCount(aBase.Width,aInput.Width));

  for Row:=0 to aBase.Width-1 do begin

   LeftOffset:=(Row div Pair^.Right.Rows)*Pair^.Left.Columns;
   RightOffset:=(Row mod Pair^.Right.Rows)*Pair^.Right.Columns;

   for Column:=0 to aInput.Width-1 do begin
    Dense[(Row*aInput.Width)+Column]:=Pair^.Left.Data[LeftOffset+(Column div Pair^.Right.Columns)]*
                                      Pair^.Right.Data[RightOffset+(Column mod Pair^.Right.Columns)];
   end;

  end;

  Delta:=aOps.Project(aInput,aOps.Load(Dense,aInput.Width));

 end else begin
  Delta:=aOps.Project(aInput,aOps.Load(Pair^.Left.Data,aInput.Width));
  Delta:=aOps.Project(Delta,aOps.Load(Pair^.Right.Data,Pair^.Right.Columns));
 end;

 result:=aOps.ScaleAdd(Delta,aOps.Load([Pair^.Scale],1),aBase,false);

end;

end.
