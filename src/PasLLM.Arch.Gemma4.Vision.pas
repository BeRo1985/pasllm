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
unit PasLLM.Arch.Gemma4.Vision;

{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

function Gemma4Image(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject;
                     const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;

implementation

uses SysUtils,Math,PasLLM.SafeTensors,PasLLM.Arch.HTDemucs.Matrix,
     PasLLM.Arch.Gemma4.Layers,PasLLM.Arch.QwenHybrid.Vision;

// Process query tiles independently to bound the bidirectional patch score matrix.
function VisionAttention(var aQuery,aKey:TPasLLMFloatDynamicArray;const aValue:TPasLLMFloatDynamicArray;
                         const aColumns,aRows,aHeads,aTheta:TPasLLMInt32):TPasLLMFloatDynamicArray;
const Tile=32;
var Scores:TPasLLMFloatDynamicArray;
    Tokens,Width,HeadWidth,Head,Row,Column,Base,First,Count,Index:TPasLLMInt32;
    Highest,Sum:TPasLLMDouble;
begin

 // Resolve the patch and head dimensions before applying axial RoPE.
 result:=nil;
 Tokens:=aColumns*aRows;
 Width:=length(aQuery) div Tokens;
 HeadWidth:=Width div aHeads;
 if ((HeadWidth mod 4)<>0) or (HeadWidth<=0) or (length(aQuery)<>length(aKey)) or (length(aKey)<>length(aValue)) then begin
  raise EConvertError.Create('Invalid Gemma 4 vision attention dimensions');
 end;

 for Row:=0 to Tokens-1 do begin
  for Head:=0 to aHeads-1 do begin
   Base:=(Row*Width)+(Head*HeadWidth);
   GemmaRotate(aQuery,Base,HeadWidth div 2,Row mod aColumns,aTheta,1.0);
   GemmaRotate(aKey,Base,HeadWidth div 2,Row mod aColumns,aTheta,1.0);
   inc(Base,HeadWidth div 2);
   GemmaRotate(aQuery,Base,HeadWidth div 2,Row div aColumns,aTheta,1.0);
   GemmaRotate(aKey,Base,HeadWidth div 2,Row div aColumns,aTheta,1.0);
  end;
 end;

 // Compute one query tile against all keys before multiplying by the values.
 SetLength(result,length(aQuery));
 SetLength(Scores,min(Tile,Tokens)*Tokens);
 for Head:=0 to aHeads-1 do begin
  First:=0;
  while First<Tokens do begin
   Count:=min(Tile,Tokens-First);
   Base:=(First*Width)+(Head*HeadWidth);
   HTDemucsMultiply(Count,Tokens,HeadWidth,@aQuery[Base],Width,@aKey[Head*HeadWidth],Width,@Scores[0],Tokens,false,true);

   for Row:=0 to Count-1 do begin
    Index:=Row*Tokens;
    Highest:=Scores[Index];
    for Column:=1 to Tokens-1 do begin
     Highest:=max(Highest,Scores[Index+Column]);
    end;
    Sum:=0.0;
    for Column:=0 to Tokens-1 do begin
     Scores[Index+Column]:=exp(Scores[Index+Column]-Highest);
     Sum:=Sum+Scores[Index+Column];
    end;
    for Column:=0 to Tokens-1 do begin
     Scores[Index+Column]:=Scores[Index+Column]/Sum;
    end;
   end;

   HTDemucsMultiply(Count,HeadWidth,Tokens,@Scores[0],Tokens,@aValue[Head*HeadWidth],Width,@result[Base],Width,false,false);
   inc(First,Count);
  end;
 end;

end;

function Gemma4Image(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject;
                     const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
const Model='model.vision_tower.';
var Pixels:TPasLLMUInt8DynamicArray;
    Patches,Hidden,ColumnPositions,RowPositions,Norm,Query,Key,Value,Branch,Gate,Up,Pooled:TPasLLMFloatDynamicArray;
    Shape:TPasLLMSafeTensorsShape;
    Patch,Pool,Budget,Columns,Rows,Width,Heads,Depth,Theta,HeadWidth,Layer:TPasLLMInt32;
    Row,Column,PatchRow,PatchColumn,Channel,Index,Base,Target,Source,PatchWidth:TPasLLMInt32;
    Epsilon,Factor:TPasLLMDouble;
    Params:TPasJSONItemObject;
    HFPrefix,GGUFPrefix,Name:string;

 procedure Normalize(var aValues:TPasLLMFloatDynamicArray;const aHF,aGG:string;const aWidth:TPasLLMInt32);
 begin
  GemmaNorm(aValues,aWeights.Read(GemmaName(aWeights,HFPrefix+aHF+'.weight',GGUFPrefix+aGG+'.weight')),aWidth,Epsilon);
 end;

 function Project(const aHF,aGG:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=GemmaProject(aWeights,HFPrefix+aHF,GGUFPrefix+aGG,aInput,aWidth);
 end;

begin

 // Validate the packed image and the projector geometry.
 if (not assigned(aConfig)) or (aImage.Width<=0) or (aImage.Height<=0) or
    (length(aImage.RGB)<>TPasLLMInt64(aImage.Width)*aImage.Height*3) then begin
  raise EConvertError.Create('Gemma 4 requires a vision projector and packed RGB image');
 end;
 Patch:=TPasJSON.GetInt64(aConfig.Properties['patch_size'],16);
 Pool:=TPasJSON.GetInt64(aConfig.Properties['pooling_kernel_size'],3);
 Budget:=TPasJSON.GetInt64(aConfig.Properties['default_output_length'],280);
 Width:=TPasJSON.GetInt64(aConfig.Properties['hidden_size'],768);
 Heads:=TPasJSON.GetInt64(aConfig.Properties['num_attention_heads'],12);
 Depth:=TPasJSON.GetInt64(aConfig.Properties['num_hidden_layers'],16);
 Epsilon:=TPasJSON.GetNumber(aConfig.Properties['rms_norm_eps'],1e-6);
 Theta:=100;
 Params:=aConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 if assigned(Params) then begin
  Theta:=TPasJSON.GetInt64(Params.Properties['rope_theta'],100);
 end;
 if (Width<=0) or (Patch<=0) or (Pool<=0) or (Budget<=0) or (Heads<=0) or (Depth<0) or
    TPasJSON.GetBoolean(aConfig.Properties['standardize'],false) then begin
  raise EConvertError.Create('Unsupported Gemma 4 vision configuration');
 end;

 // Resize in multiples of pooled patch size while preserving the processor's aspect budget.
 result.Width:=min(Budget,max(1,floor(sqrt(Budget*(aImage.Width/aImage.Height)))));
 result.Height:=min(Budget,max(1,floor(sqrt(Budget*(aImage.Height/aImage.Width)))));
 Columns:=result.Width*Pool;
 Rows:=result.Height*Pool;
 Pixels:=PasLLMResizeRGB(aImage,Columns*Patch,Rows*Patch);
 PatchWidth:=3*Patch*Patch;
 SetLength(Patches,TPasLLMSizeInt(Rows)*Columns*PatchWidth);

 // Pack the RGB samples in the order used by the patch filters.
 for Row:=0 to Rows-1 do begin
  for Column:=0 to Columns-1 do begin
   Base:=((Row*Columns)+Column)*PatchWidth;
   for PatchRow:=0 to Patch-1 do begin
    for PatchColumn:=0 to Patch-1 do begin
     Source:=((((Row*Patch)+PatchRow)*Columns*Patch)+((Column*Patch)+PatchColumn))*3;
     for Channel:=0 to 2 do begin
      if aWeights.GGUF then begin
       Index:=((Channel*Patch)+PatchRow)*Patch+PatchColumn;
      end else begin
       Index:=(((PatchRow*Patch)+PatchColumn)*3)+Channel;
      end;
      Patches[Base+Index]:=(Pixels[Source+Channel]/127.5)-1.0;
     end;
    end;
   end;
  end;
 end;

 // Add the learned horizontal and vertical positions to each patch.
 Hidden:=GemmaProject(aWeights,Model+'patch_embedder.input_proj','v.patch_embd',Patches,PatchWidth);
 Patches:=nil;
 Name:=GemmaName(aWeights,Model+'patch_embedder.position_embedding_table','v.position_embd.weight');
 Shape:=aWeights.Shape(Name);
 if (length(Shape)<>3) or (Shape[0]<>2) or (Shape[1]<max(Columns,Rows)) or (Shape[2]<>Width) then begin
  raise EConvertError.Create('Invalid Gemma 4 patch position table');
 end;
 ColumnPositions:=aWeights.Slice(Name,0,TPasLLMInt64(Columns)*Width);
 RowPositions:=aWeights.Slice(Name,Shape[1]*Width,TPasLLMInt64(Rows)*Width);
 for Row:=0 to Rows-1 do begin
  for Column:=0 to Columns-1 do begin
   Base:=((Row*Columns)+Column)*Width;
   for Channel:=0 to Width-1 do begin
    Hidden[Base+Channel]:=Hidden[Base+Channel]+ColumnPositions[(Column*Width)+Channel]+RowPositions[(Row*Width)+Channel];
   end;
  end;
 end;

 for Layer:=0 to Depth-1 do begin

  // Attend in both image directions, then add the normalized projection.
  HFPrefix:=Model+'encoder.layers.'+IntToStr(Layer)+'.';
  GGUFPrefix:='v.blk.'+IntToStr(Layer)+'.';
  Norm:=copy(Hidden);
  Normalize(Norm,'input_layernorm','ln1',Width);
  Query:=Project('self_attn.q_proj','attn_q',Norm,Width);
  Key:=Project('self_attn.k_proj','attn_k',Norm,Width);
  Value:=Project('self_attn.v_proj','attn_v',Norm,Width);
  HeadWidth:=length(Query) div (Rows*Columns*Heads);
  Normalize(Query,'self_attn.q_norm','attn_q_norm',HeadWidth);
  Normalize(Key,'self_attn.k_norm','attn_k_norm',HeadWidth);
  GemmaNorm(Value,nil,HeadWidth,Epsilon);
  Branch:=VisionAttention(Query,Key,Value,Columns,Rows,Heads,Theta);
  Branch:=Project('self_attn.o_proj','attn_out',Branch,Heads*HeadWidth);
  Normalize(Branch,'post_attention_layernorm','attn_post_norm',Width);
  GemmaResidual(Hidden,Branch);

  // The gated feed-forward branch operates independently on every patch.
  Norm:=copy(Hidden);
  Normalize(Norm,'pre_feedforward_layernorm','ln2',Width);
  Gate:=Project('mlp.gate_proj','ffn_gate',Norm,Width);
  Up:=Project('mlp.up_proj','ffn_up',Norm,Width);
  for Index:=0 to length(Gate)-1 do begin
   Gate[Index]:=GemmaGELU(Gate[Index])*Up[Index];
  end;
  Branch:=Project('mlp.down_proj','ffn_down',Gate,length(Gate) div (Rows*Columns));
  Normalize(Branch,'post_feedforward_layernorm','ffn_post_norm',Width);
  GemmaResidual(Hidden,Branch);
 end;

 // Pool exactly the live patches in each cell before the multimodal projection.
 SetLength(Pooled,TPasLLMSizeInt(result.Width)*result.Height*Width);
 Factor:=sqrt(Width)/(Pool*Pool);
 for Row:=0 to Rows-1 do begin
  for Column:=0 to Columns-1 do begin
   Base:=((Row*Columns)+Column)*Width;
   Target:=(((Row div Pool)*result.Width)+(Column div Pool))*Width;
   for Channel:=0 to Width-1 do begin
    Pooled[Target+Channel]:=Pooled[Target+Channel]+(Hidden[Base+Channel]*Factor);
   end;
  end;
 end;

 // Return one text-space embedding for every pooled patch cell.
 GemmaNorm(Pooled,nil,Width,Epsilon);
 result.Values:=GemmaProject(aWeights,'model.embed_vision.embedding_projection','mm.input_projection',Pooled,Width);

end;

end.
