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
unit PasLLM.Arch.MuLaCover.Adapter;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.MuLaCover.Symbolic,
     PasLLM.Arch.HeartMuLa.Transformer;

type { TPasLLMMuLaCoverAdapter }
     TPasLLMMuLaCoverAdapter=class
      private
       type TPasLLMHeartLinear=record
             Weight:TPasLLMFloatDynamicArray;
             Bias:TPasLLMFloatDynamicArray;
            end;
            TPasLLMCoverAttention=record
             Query:TPasLLMHeartLinear;
             Output:TPasLLMHeartLinear;
             Context:array[0..1] of TPasLLMHeartKV;
            end;
            TPasLLMCoverLayer=record
             Style:array[0..1] of TPasLLMFloatDynamicArray;
             Norm:TPasLLMFloatDynamicArray;
             GateInput:TPasLLMHeartLinear;
             GateOutput:TPasLLMHeartLinear;
             Attention:TPasLLMCoverAttention;
             Gate:TPasLLMCoverAttention;
            end;
            PPasLLMCoverLayer=^TPasLLMCoverLayer;
       var fOps:TPasLLMCondLayers;
           fLayers:array[20..27] of TPasLLMCoverLayer;
           fRotary:TPasLLMFloatDynamicArray;
           fGateRotary:TPasLLMFloatDynamicArray;
           fMask:TPasLLMUInt8DynamicArray;
           fSteps:TPasLLMInt32;
       function Linear(const aInput:TPasLLMFloatDynamicArray;const aMatrix:TPasLLMHeartLinear;
                       const aWidth:TPasLLMInt32;const aOwner:TObject=nil):TPasLLMFloatDynamicArray;
       function Attend(const aInput:TPasLLMFloatDynamicArray;const aWeights:TPasLLMCoverAttention;
                       const aTable:TPasLLMFloatDynamicArray;const aWidth,aHeadSize,aPosition,aBranch:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aOps:TPasLLMCondLayers;
                          const aCondition:TPasLLMMuLaCoverCondition;const aStyle:TPasLLMFloatDynamicArray;const aGuided:boolean);
       destructor Destroy; override;
       procedure ApplyStyle(const aLayer,aPosition,aBranch:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray);
       procedure ApplyScore(const aLayer,aPosition,aBranch:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray);
     end;

implementation

uses SysUtils,Math;

{ TPasLLMMuLaCoverAdapter }

constructor TPasLLMMuLaCoverAdapter.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aOps:TPasLLMCondLayers;
                                           const aCondition:TPasLLMMuLaCoverCondition;const aStyle:TPasLLMFloatDynamicArray;
                                           const aGuided:boolean);
var LayerIndex,Branch,Index,Row,Track:TPasLLMInt32;
    Prefix,Cross,Adapter:string;
    Layer:PPasLLMCoverLayer;
    StyleMLP,Fuse,Expand,GateContext:TPasLLMHeartLinear;
    Projections:array[0..2] of TPasLLMHeartLinear;
    Inputs:array[0..2] of TPasLLMFloatDynamicArray;
    Style,Values,Fused,Current,GateValues:TPasLLMFloatDynamicArray;
    Previous:array[0..1] of TPasLLMFloatDynamicArray;
    ScoreStack:TPasLLMHeartStack;
    Cache:TPasLLMHeartCache;

 function Load(const aName:string;const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMHeartLinear;
 begin
  result.Weight:=HeartWeight(aCheckpoint,aName+'.weight',[aOutputs,aInputs]).ReadAsFloats;
  if aBias then begin
   result.Bias:=HeartWeight(aCheckpoint,aName+'.bias',[aOutputs]).ReadAsFloats;
  end else begin
   result.Bias:=nil;
  end;
 end;

 procedure PrepareAttention(const aName:string;const aContext,aTable:TPasLLMFloatDynamicArray;
                            const aWidth,aHeadSize:TPasLLMInt32;var aAttention:TPasLLMCoverAttention);
 var Keys:TPasLLMFloatDynamicArray;
 begin

  if Branch=0 then begin
   aAttention.Query:=Load(aName+'.q_proj',aWidth,aWidth,false);
   aAttention.Output:=Load(aName+'.output_proj',aWidth,aWidth,false);
  end;

  Keys:=Linear(aContext,Load(aName+'.k_proj',aWidth,aWidth,false),aWidth);
  HeartRotate(Keys,aTable,aWidth,aHeadSize,0);
  aAttention.Context[Branch].Keys:=Keys;
  aAttention.Context[Branch].Values:=Linear(aContext,Load(aName+'.v_proj',aWidth,aWidth,false),aWidth);

 end;

begin

 inherited Create;

 fOps:=aOps;
 fSteps:=aCondition.Steps;
 if (fSteps<1) or (fSteps>5000) or (length(aStyle)<>1024) then begin
  raise EArgumentException.Create('Invalid MuLaCover score length or style width');
 end;
 if (length(aCondition.PianoRoll)<>(fSteps*256)) or (length(aCondition.DrumPianoRoll)<>(fSteps*128)) or
    (length(aCondition.Chroma)<>(fSteps*12)) or (length(aCondition.ContextMask)<>fSteps) then begin
  raise EArgumentException.Create('Invalid MuLaCover score tensor shape');
 end;

 fMask:=copy(aCondition.ContextMask);
 fRotary:=HeartRotaryTable(384,8192);
 fGateRotary:=HeartRotaryTable(12,8192);
 Previous[0]:=nil;
 Previous[1]:=nil;

 // The cumulative symbolic context depends on the score and branch, but never on the generated audio.
 for LayerIndex:=low(fLayers) to high(fLayers) do begin

  Layer:=@fLayers[LayerIndex];
  Prefix:='peft_layers.'+IntToStr(LayerIndex)+'.';
  Cross:=Prefix+'cross_attn.';
  Adapter:=Prefix+'adaptor.';
  StyleMLP:=Load('tag_mlp_layers.'+IntToStr(LayerIndex)+'.mlp',1024,6144,true);
  Projections[0]:=Load(Adapter+'pianoroll_proj',256,24,true);
  Projections[1]:=Load(Adapter+'drum_pianoroll_proj',128,24,true);
  Projections[2]:=Load(Adapter+'chord_proj',12,24,true);
  Fuse:=Load(Adapter+'fusion_proj',72,512,true);
  Expand:=Load(Adapter+'out_proj',512,3072,true);
  Layer^.Norm:=HeartWeight(aCheckpoint,Cross+'norm.scale',[3072]).ReadAsFloats;
  Layer^.GateInput:=Load(Cross+'x_gate_proj',3072,12,true);
  GateContext:=Load(Cross+'context_gate_proj',3072,12,true);
  Layer^.GateOutput:=Load(Cross+'gate_proj',12,1,true);

  ScoreStack:=TPasLLMHeartStack.Create(aCheckpoint,Adapter+'decoder.',TPasLLMHeartStackKind.Score,fOps);
  try

   for Branch:=0 to ord(aGuided) do begin

    Style:=copy(aStyle);
    for Index:=0 to length(Style)-1 do begin
     if Branch=1 then begin
      Style[Index]:=-1.0;
     end;
     Style[Index]:=Style[Index]/(1.0+exp(-TPasLLMDouble(Style[Index])));
    end;
    Layer^.Style[Branch]:=Linear(Style,StyleMLP,1024);

    Inputs[0]:=aCondition.PianoRoll;
    Inputs[1]:=aCondition.DrumPianoRoll;
    Inputs[2]:=aCondition.Chroma;
    SetLength(Fused,fSteps*72);
    for Track:=0 to 2 do begin

     if Branch=1 then begin
      Values:=copy(Inputs[Track]);
      for Index:=0 to length(Values)-1 do begin
       Values[Index]:=-1.0;
      end;
     end else begin
      Values:=Inputs[Track];
     end;

     Values:=Linear(Values,Projections[Track],length(Values) div fSteps);
     for Row:=0 to fSteps-1 do begin
      Move(Values[Row*24],Fused[(Row*72)+(Track*24)],24*SizeOf(TPasLLMFloat));
     end;

    end;

    // Each adaptor encodes the entire beat grid with bidirectional attention.
    Cache:=Default(TPasLLMHeartCache);
    Values:=Linear(Fused,Fuse,72);
    Values:=ScoreStack.Evaluate(Values,Cache,nil,nil,0,fMask);
    Current:=Linear(Values,Expand,512);
    if assigned(Previous[Branch]) then begin
     for Index:=0 to length(Current)-1 do begin
      Current[Index]:=Current[Index]+Previous[Branch][Index];
     end;
    end;
    Previous[Branch]:=Current;

    PrepareAttention(Cross+'attn',Current,fRotary,3072,384,Layer^.Attention);
    GateValues:=Linear(Current,GateContext,3072);
    PrepareAttention(Cross+'gate',GateValues,fGateRotary,12,12,Layer^.Gate);

   end;

  finally
   FreeAndNil(ScoreStack);
  end;

 end;

end;

destructor TPasLLMMuLaCoverAdapter.Destroy;
begin

 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;

 inherited Destroy;

end;

function TPasLLMMuLaCoverAdapter.Linear(const aInput:TPasLLMFloatDynamicArray;const aMatrix:TPasLLMHeartLinear;
                                        const aWidth:TPasLLMInt32;const aOwner:TObject):TPasLLMFloatDynamicArray;
var Index:TPasLLMSizeInt;
begin

 result:=HeartProject(fOps,aInput,aMatrix.Weight,aWidth,aOwner);
 if length(aMatrix.Bias)>0 then begin
  for Index:=0 to length(result)-1 do begin
   result[Index]:=result[Index]+aMatrix.Bias[Index mod length(aMatrix.Bias)];
  end;
 end;

end;

function TPasLLMMuLaCoverAdapter.Attend(const aInput:TPasLLMFloatDynamicArray;const aWeights:TPasLLMCoverAttention;
                                        const aTable:TPasLLMFloatDynamicArray;const aWidth,aHeadSize,aPosition,aBranch:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Query,Values:TPasLLMFloatDynamicArray;
begin

 Query:=Linear(aInput,aWeights.Query,aWidth,self);
 HeartRotate(Query,aTable,aWidth,aHeadSize,aPosition);
 Values:=HeartAttention(Query,aWeights.Context[aBranch].Keys,aWeights.Context[aBranch].Values,aWidth,aWidth,
                        aHeadSize,fSteps,aPosition,false,fMask);
 result:=Linear(Values,aWeights.Output,aWidth,self);

end;

procedure TPasLLMMuLaCoverAdapter.ApplyStyle(const aLayer,aPosition,aBranch:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray);
var Row,Column,Offset:TPasLLMInt32;
    Style:TPasLLMFloatDynamicArray;
begin

 if aLayer<low(fLayers) then begin
  exit;
 end;

 Style:=fLayers[aLayer].Style[aBranch];
 for Row:=0 to (length(aHidden) div 3072)-1 do begin
  Offset:=Row*3072;
  for Column:=0 to 3071 do begin
   aHidden[Offset+Column]:=(aHidden[Offset+Column]*(1.0+Style[Column]))+Style[3072+Column];
  end;
 end;

end;

procedure TPasLLMMuLaCoverAdapter.ApplyScore(const aLayer,aPosition,aBranch:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray);
var Layer:PPasLLMCoverLayer;
    Normal,Values,Gate:TPasLLMFloatDynamicArray;
    Row,Column,Offset:TPasLLMInt32;
    Factor:TPasLLMFloat;
begin

 if aLayer<low(fLayers) then begin
  exit;
 end;

 // Gate a full-width cross-attention residual with a separate 12-dimensional attention.
 Layer:=@fLayers[aLayer];
 Normal:=HeartNorm(aHidden,Layer^.Norm);
 Values:=Attend(Normal,Layer^.Attention,fRotary,3072,384,aPosition,aBranch);
 Gate:=Linear(Normal,Layer^.GateInput,3072,self);
 Gate:=Attend(Gate,Layer^.Gate,fGateRotary,12,12,aPosition,aBranch);
 Gate:=Linear(Gate,Layer^.GateOutput,12,self);
 for Row:=0 to length(Gate)-1 do begin
  Offset:=Row*3072;
  Factor:=tanh(Gate[Row]);
  for Column:=0 to 3071 do begin
   aHidden[Offset+Column]:=aHidden[Offset+Column]+(Factor*Values[Offset+Column]);
  end;
 end;

end;

end.
