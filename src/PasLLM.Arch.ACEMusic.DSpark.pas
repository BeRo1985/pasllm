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
unit PasLLM.Arch.ACEMusic.DSpark;
{$i PasLLM.inc}

// Speculative music decoding combines target features with a short causal draft and a Markov bias.
interface

uses Classes,SysUtils,PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.ACEMusic.Weights;

// The drafter shares the target vocabulary and owns its attention history.
type TPasLLMFlashDraftCache=array[0..4] of TPasLLMFloatDynamicArray;

     { TPasLLMFlashDrafter }
     TPasLLMFlashDrafter=class
      private
       fTarget:TPasLLMFlashWeights;
       fWeights:TPasLLMFlashWeights;
       fDepth:TPasLLMInt32;
       fContext:TPasLLMInt32;
       fFeatures:TPasLLMFloatDynamicArray;
       fKeys:TPasLLMFlashDraftCache;
       fValues:TPasLLMFlashDraftCache;
       procedure Project(const aIndex:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray;const aAnchor:boolean;
                         out aQuery:TPasLLMFloatDynamicArray);
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU;
                          const aTarget:TPasLLMFlashWeights;const aDepth:TPasLLMInt32);
       destructor Destroy; override;
       procedure Reset;
       procedure Capture(const aLayer:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
       procedure Append(const aCount:TPasLLMInt32);
       function Propose(const aAnchor,aCount:TPasLLMInt32):TPasLLMInt32DynamicArray;
     end;

implementation

uses Math,PasLLM.Arch.QwenHybrid;

{ TPasLLMFlashDrafter }

// The draft model uses the same device as the target model.
constructor TPasLLMFlashDrafter.Create(const aDirectory:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU;
                                      const aTarget:TPasLLMFlashWeights;const aDepth:TPasLLMInt32);
begin
 inherited Create;
 fTarget:=aTarget;
 fDepth:=aDepth;
 fWeights:=TPasLLMFlashWeights.Create(IncludeTrailingPathDelimiter(aDirectory)+'model.safetensors',aPool,aGPU);
end;

// Only the draft weights belong to this object.
destructor TPasLLMFlashDrafter.Destroy;
begin
 FreeAndNil(fWeights);
 inherited Destroy;
end;

// A new prefix invalidates the logical cache without releasing its capacity.
procedure TPasLLMFlashDrafter.Reset;
begin
 fContext:=0;
 fFeatures:=nil;
end;

// Visit is called on entry. Read the residual after layers 1, 6, the last
// shared layer and the third and sixth layers of the final eight.
procedure TPasLLMFlashDrafter.Capture(const aLayer:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
var Slot,Row,EndLoop:TPasLLMInt32;
begin
 EndLoop:=8+(fDepth*8);
 if aLayer=2 then begin
  Slot:=0;
  SetLength(fFeatures,length(aHidden)*5);
 end else if aLayer=7 then begin
  Slot:=1;
 end else if aLayer=EndLoop then begin
  Slot:=2;
 end else if aLayer=(EndLoop+3) then begin
  Slot:=3;
 end else if aLayer=(EndLoop+6) then begin
  Slot:=4;
 end else begin
  exit;
 end;

 // The five captured features occupy consecutive slices within each token row.
 for Row:=0 to (length(aHidden) div FlashWidth)-1 do begin
  Move(aHidden[Row*FlashWidth],fFeatures[((Row*5)+Slot)*FlashWidth],FlashWidth*4);
 end;
end;

// The draft uses all 256 rotary dimensions, including the columns left
// unrotated by the target.
procedure Rotate(var aRows:TPasLLMFloatDynamicArray;const aHeads,aStart:TPasLLMInt32);
var Index,Column,Base:TPasLLMInt32;
    Angle,C,S,A,B,Frequency:TPasLLMFloat;
begin
 for Column:=0 to 127 do begin
  Frequency:=Power(10000000.0,-Column/128.0);
  for Index:=0 to (length(aRows) div 256)-1 do begin
   Angle:=(aStart+(Index div aHeads))*Frequency;
   C:=cos(Angle);
   S:=sin(Angle);
   Base:=(Index*256)+Column;
   A:=aRows[Base];
   B:=aRows[Base+128];
   aRows[Base]:=(A*C)-(B*S);
   aRows[Base+128]:=(A*S)+(B*C);
  end;
 end;
end;

// Each draft layer caches keys and values for verified features and the current anchor.
procedure TPasLLMFlashDrafter.Project(const aIndex:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray;
                                      const aAnchor:boolean;out aQuery:TPasLLMFloatDynamicArray);
var Prefix:string;
    Input,Keys,Values:TPasLLMFloatDynamicArray;
    Size:TPasLLMInt32;
begin

 // The normalized input feeds the query and both cache projections.
 Prefix:='layers.'+IntToStr(aIndex)+'.';
 Input:=PasLLMQwenNorm(aHidden,fWeights.Vector(Prefix+'input_layernorm.weight',2048),1e-6,true);
 Prefix:=Prefix+'self_attn.';
 aQuery:=nil;
 if aAnchor then begin
  aQuery:=fWeights.Affine(Prefix+'q_proj',Input,2048,2048,false);
  aQuery:=PasLLMQwenNorm(aQuery,fWeights.Vector(Prefix+'q_norm.weight',256),1e-6,true);
  Rotate(aQuery,8,fContext);
  SetLength(Input,2048);
 end;

 // Grouped keys are normalized before rotation at the absolute context offset.
 Keys:=fWeights.Affine(Prefix+'k_proj',Input,2048,512,false);
 Keys:=PasLLMQwenNorm(Keys,fWeights.Vector(Prefix+'k_norm.weight',256),1e-6,true);
 Rotate(Keys,2,fContext);
 Values:=fWeights.Affine(Prefix+'v_proj',Input,2048,512,false);
 Size:=(fContext*512)+length(Keys);
 if Size>length(fKeys[aIndex]) then begin
  Size:=max(Size,max(512*128,2*length(fKeys[aIndex])));
  SetLength(fKeys[aIndex],Size);
  SetLength(fValues[aIndex],Size);
 end;
 Move(Keys[0],fKeys[aIndex][fContext*512],length(Keys)*4);
 Move(Values[0],fValues[aIndex][fContext*512],length(Values)*4);
end;

// Verified positions enter the cache through their target features. The
// previous anchor is overwritten at the same offset.
procedure TPasLLMFlashDrafter.Append(const aCount:TPasLLMInt32);
var Hidden,Unused:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin
 if (aCount<1) or (aCount>(length(fFeatures) div 10240)) or ((fContext+aCount)>24576) then begin
  raise EArgumentException.Create('Invalid DSpark feature count');
 end;

 // The input projection combines the five feature slices for each accepted token.
 SetLength(fFeatures,aCount*10240);
 Hidden:=fWeights.Affine('fc',fFeatures,10240,2048,false);
 Hidden:=PasLLMQwenNorm(Hidden,fWeights.Vector('hidden_norm.weight',2048),1e-6,true);
 for Index:=0 to 4 do begin
  Project(Index,Hidden,false,Unused);
 end;
 inc(fContext,aCount);
end;

// The returned sequence starts with the anchor and continues with greedy draft tokens.
function TPasLLMFlashDrafter.Propose(const aAnchor,aCount:TPasLLMInt32):TPasLLMInt32DynamicArray;
// The restricted head contains music tokens and the stop-token range.
const Stride=FlashVocabulary-FlashEndText;
var Prefix:string;
    Hidden,Query,Mixed,Input,Logits,Bias:TPasLLMFloatDynamicArray;
    IDs:TPasLLMInt32DynamicArray;
    Index,Slot,Token,Best,Base:TPasLLMInt32;
begin

 // The anchor occupies the first position and mask tokens fill the other positions.
 result:=nil;
 if (aCount<1) or (aCount>8) or (aAnchor<FlashMusicFirst) or (aAnchor>=FlashVocabulary) then begin
  raise EArgumentException.Create('Invalid DSpark anchor or block size');
 end;
 SetLength(IDs,aCount);
 IDs[0]:=aAnchor;
 for Index:=1 to aCount-1 do begin
  IDs[Index]:=FlashMusicFirst;
 end;

 // The draft sees all candidate positions in a single pass.
 Hidden:=fTarget.Embeddings('model.language_model.embed_tokens.weight',IDs,2048);
 Hidden:=PasLLMQwenNorm(Hidden,fWeights.Vector('hidden_norm.weight',2048),1e-6,true);
 for Index:=0 to 4 do begin
  Prefix:='layers.'+IntToStr(Index)+'.';
  Project(Index,Hidden,true,Query);
  Mixed:=fWeights.HostAttention(Query,fKeys[Index],fValues[Index],2048,512,256,0,-1,nil,nil,nil,fContext+1);
  FlashAdd(Hidden,fWeights.Affine(Prefix+'self_attn.o_proj',Mixed,2048,2048,false));
  Input:=PasLLMQwenNorm(Hidden,fWeights.Vector(Prefix+'post_attention_layernorm.weight',2048),1e-6,true);
  FlashAdd(Hidden,PasLLMQwenDenseMLP(fWeights,Prefix+'mlp.',Input,aCount));
 end;

 // The target embedding table supplies the output projection.
 Hidden:=PasLLMQwenNorm(Hidden,fWeights.Vector('norm.weight',2048),1e-6,true);
 Logits:=fTarget.LinearRows('music_head',Hidden,2048);

 // Only the Markov bias depends on the proposal in the preceding slot.
 SetLength(result,aCount+1);
 result[0]:=aAnchor;
 for Slot:=0 to aCount-1 do begin
  Input:=fWeights.Slice('markov_head.markov_w1.weight',result[Slot]*256,256);
  Bias:=fWeights.Linear('music_bias',Input);
  Base:=Slot*Stride;
  Best:=FlashMusicFirst-FlashEndText;
  for Token:=Best+1 to Stride-1 do begin
   if (Logits[Base+Token]+Bias[Token])>(Logits[Base+Best]+Bias[Best]) then begin
    Best:=Token;
   end;
  end;
  result[Slot+1]:=Best+FlashEndText;
 end;
end;

end.
