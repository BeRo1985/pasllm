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
unit PasLLM.Arch.Inkling.Vision;

{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

function PasLLMInklingImage(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject;
                            const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;

implementation

uses SysUtils,Math,PasLLM.Arch.HeartMuLa.Transformer;

const Visual='model.visual.';
      Backbone=Visual+'backbone.';

// Approximate the Gaussian CDF to single-precision accuracy for the erf form of GELU.
procedure Activate(var aRows:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
    Value,Z,T,Tail:TPasLLMDouble;
begin

 for Index:=0 to length(aRows)-1 do begin
  Value:=aRows[Index];
  Z:=abs(Value)/sqrt(2.0);
  T:=1.0/(1.0+(0.3275911*Z));
  Tail:=((((((((1.061405429*T)-1.453152027)*T)+1.421413741)*T)-0.284496736)*T)+0.254829592)*T;
  Tail:=0.5*(Tail*exp(-(Z*Z)));
  if Value<0.0 then begin
   aRows[Index]:=Value*Tail;
  end else begin
   aRows[Index]:=Value*(1.0-Tail);
  end;
 end;

end;

function Normalize(const aRows,aScale,aBias:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                   const aEpsilon:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Index,Column,Offset:TPasLLMInt32;
    Mean,Energy,Delta,Factor:TPasLLMDouble;
begin

 if (length(aScale)<>aWidth) or (length(aBias)<>aWidth) then begin
  raise EConvertError.Create('Invalid Inkling vision normalization shape');
 end;
 result:=nil;
 SetLength(result,length(aRows));
 for Index:=0 to (length(aRows) div aWidth)-1 do begin

  Offset:=Index*aWidth;
  Mean:=0.0;
  for Column:=0 to aWidth-1 do begin
   Mean:=Mean+aRows[Offset+Column];
  end;
  Mean:=Mean/aWidth;

  Energy:=0.0;
  for Column:=0 to aWidth-1 do begin
   Delta:=aRows[Offset+Column]-Mean;
   Energy:=Energy+(Delta*Delta);
  end;
  Factor:=1.0/sqrt((Energy/aWidth)+aEpsilon);
  for Column:=0 to aWidth-1 do begin
   result[Offset+Column]:=(((aRows[Offset+Column]-Mean)*Factor)*aScale[Column])+aBias[Column];
  end;

 end;

end;

// Preserve the class position and rotate width pairs first, followed by the independently rotated height pairs.
procedure Rotate(var aQ,aK:TPasLLMFloatDynamicArray;const aX,aY:TPasLLMInt32DynamicArray;
                 const aWidth,aHeads:TPasLLMInt32);
var Row,Head,Pair,Pairs,Dim,Coordinate,Index:TPasLLMInt32;
    Angle,C,S,X1,X2:TPasLLMDouble;
begin

 Dim:=aWidth div aHeads;
 Pairs:=Dim div 4;
 for Row:=1 to length(aX)-1 do begin
  for Pair:=0 to (Dim div 2)-1 do begin
   if Pair<Pairs then begin
    Coordinate:=aX[Row];
   end else begin
    Coordinate:=aY[Row];
   end;
   Angle:=Coordinate*power(10000.0,-TPasLLMDouble(Pair mod Pairs)/Pairs);
   C:=cos(Angle);
   S:=sin(Angle);
   for Head:=0 to aHeads-1 do begin
    Index:=((Row*aWidth)+(Head*Dim))+(Pair*2);
    X1:=aQ[Index];
    X2:=aQ[Index+1];
    aQ[Index]:=(X1*C)-(X2*S);
    aQ[Index+1]:=(X1*S)+(X2*C);
    X1:=aK[Index];
    X2:=aK[Index+1];
    aK[Index]:=(X1*C)-(X2*S);
    aK[Index+1]:=(X1*S)+(X2*C);
   end;
  end;
 end;

end;

function PasLLMInklingImage(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject;
                            const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
var Patch,Merge,Grid,Width,Heads,Layers,Rows,PatchRows,PatchCols,PatchWidth,Row,Column,Block,Index,Channel,
    TileX,TileY,LocalX,LocalY,X,Y,SourceX,SourceY,Offset,X0,Y0,X1,Y1,ProjectorWidth:TPasLLMInt32;
    PosX,PosY:TPasLLMInt32DynamicArray;
    HF,GG:string;
    Patches,State,Positions,ClassToken,ClassPosition,Base,Q,K,V,Branch,Scale:TPasLLMFloatDynamicArray;
    Epsilon,Pixel:TPasLLMFloat;
    FX,FY,WX,WY:TPasLLMDouble;

 function Name(const aHF,aGG:string):string;
 begin
  if aWeights.GGUF then begin
   result:=aGG;
  end else begin
   result:=aHF;
  end;
 end;

 function Linear(const aHF,aGG:string;const aRows:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
 var Key:string;
     Bias:TPasLLMFloatDynamicArray;
     Index:TPasLLMSizeInt;
 begin

  Key:=Name(aHF,aGG);
  result:=aWeights.LinearRows(Key+'.weight',aRows,aWidth);
  if aWeights.Has(Key+'.bias') then begin
   Bias:=aWeights.Read(Key+'.bias');
   if length(Bias)<>(length(result) div (length(aRows) div aWidth)) then begin
    raise EConvertError.Create('Invalid Inkling vision bias '+Key);
   end;
   for Index:=0 to length(result)-1 do begin
    result[Index]:=result[Index]+Bias[Index mod length(Bias)];
   end;
  end;

 end;

 function LN(const aHF,aGG:string;const aRows:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
 var Key:string;
 begin
  Key:=Name(aHF,aGG);
  result:=Normalize(aRows,aWeights.Read(Key+'.weight'),aWeights.Read(Key+'.bias'),Width,Epsilon);
 end;

 procedure Residual(const aBranch,aScale:TPasLLMFloatDynamicArray);
 var Index:TPasLLMSizeInt;
 begin
  if (length(aScale)<>Width) or (length(aBranch)<>length(State)) then begin
   raise EConvertError.Create('Invalid Inkling vision residual');
  end;
  for Index:=0 to length(State)-1 do begin
   State[Index]:=State[Index]+(aBranch[Index]*aScale[Index mod Width]);
  end;
 end;

begin

 if not assigned(aConfig) then begin
  raise EConvertError.Create('Missing Inkling vision configuration');
 end;
 Patch:=TPasJSON.GetInt64(aConfig.Properties['native_patch_size'],TPasJSON.GetInt64(aConfig.Properties['patch_size'],20));
 Merge:=TPasJSON.GetInt64(aConfig.Properties['adapter_merge_size'],TPasJSON.GetInt64(aConfig.Properties['spatial_merge_size'],2));
 Grid:=TPasJSON.GetInt64(aConfig.Properties['posemb_grid_size'],32);
 Width:=TPasJSON.GetInt64(aConfig.Properties['hidden_size'],1024);
 Heads:=TPasJSON.GetInt64(aConfig.Properties['num_attention_heads'],16);
 Layers:=TPasJSON.GetInt64(aConfig.Properties['num_hidden_layers'],23);
 Epsilon:=TPasJSON.GetNumber(aConfig.Properties['layer_norm_eps'],1e-5);
 if (Patch<1) or (Merge<1) or (Grid<1) or (Heads<1) or (Width<1) or ((Width mod (4*Heads))<>0) or
    (aImage.Width<1) or (aImage.Height<1) or ((TPasLLMInt64(aImage.Width)*aImage.Height)<>(length(aImage.RGB) div 3)) or
    ((length(aImage.RGB) mod 3)<>0) then begin
  raise EArgumentException.Create('Invalid Inkling RGB image or vision dimensions');
 end;

 // Fill missing pixels on the right and bottom with -1 before applying the RGB normalization.
 PatchWidth:=(Patch*Patch)*3;
 result.Width:=((aImage.Width-1) div (Patch*Merge))+1;
 result.Height:=((aImage.Height-1) div (Patch*Merge))+1;
 PatchCols:=result.Width*Merge;
 PatchRows:=result.Height*Merge;
 if (TPasLLMInt64(PatchCols)*PatchRows)>((high(TPasLLMInt32) div max(Width,PatchWidth))-1) then begin
  raise ERangeError.Create('Inkling patch grid exceeds tensor dimensions');
 end;
 Rows:=(PatchCols*PatchRows)+1;
 SetLength(Patches,(Rows-1)*PatchWidth);
 SetLength(PosX,Rows);
 SetLength(PosY,Rows);
 Row:=0;
 for TileY:=0 to result.Height-1 do begin
  for TileX:=0 to result.Width-1 do begin
   for LocalY:=0 to Merge-1 do begin
    for LocalX:=0 to Merge-1 do begin
     inc(Row);
     PosX[Row]:=((TileX*Merge)+LocalX)+1;
     PosY[Row]:=((TileY*Merge)+LocalY)+1;
     for Y:=0 to Patch-1 do begin
      SourceY:=((PosY[Row]-1)*Patch)+Y;
      for X:=0 to Patch-1 do begin
       SourceX:=((PosX[Row]-1)*Patch)+X;
       for Channel:=0 to 2 do begin
        if (SourceX<aImage.Width) and (SourceY<aImage.Height) then begin
         Pixel:=aImage.RGB[(((SourceY*aImage.Width)+SourceX)*3)+Channel];
        end else begin
         Pixel:=-1.0;
        end;
        if aWeights.GGUF then begin
         Offset:=(((Channel*Patch)+Y)*Patch)+X;
        end else begin
         Offset:=(((Y*Patch)+X)*3)+Channel;
        end;
        Patches[((Row-1)*PatchWidth)+Offset]:=(Pixel/127.5)-1.0;
       end;
      end;
     end;
    end;
   end;
  end;
 end;

 // Interpolate the learned square position table at patch centers and prepend the separate class token.
 Base:=Linear(Backbone+'embeddings.patch_embedding','v.patch_embd',Patches,PatchWidth);
 Positions:=aWeights.Read(Name(Backbone+'embeddings.position_embedding','v.position_embd.weight'));
 ClassToken:=aWeights.Read(Name(Backbone+'embeddings.class_embedding','v.class_embd'));
 ClassPosition:=aWeights.Read(Name(Backbone+'embeddings.cls_position_embedding','v.class_position_embd.weight'));
 if (length(Positions)<>((Grid*Grid)*Width)) or (length(ClassToken)<>Width) or (length(ClassPosition)<>Width) or
    (length(Base)<>((Rows-1)*Width)) then begin
  raise EConvertError.Create('Invalid Inkling vision embedding dimensions');
 end;
 SetLength(State,Rows*Width);
 for Column:=0 to Width-1 do begin
  State[Column]:=ClassToken[Column]+ClassPosition[Column];
 end;

 for Row:=1 to Rows-1 do begin
  FX:=max(0.0,min(TPasLLMDouble(Grid-1),(((PosX[Row]-0.5)*Grid)/PatchCols)-0.5));
  FY:=max(0.0,min(TPasLLMDouble(Grid-1),(((PosY[Row]-0.5)*Grid)/PatchRows)-0.5));
  X0:=trunc(FX);
  Y0:=trunc(FY);
  X1:=min(X0+1,Grid-1);
  Y1:=min(Y0+1,Grid-1);
  WX:=FX-X0;
  WY:=FY-Y0;
  for Column:=0 to Width-1 do begin
   State[(Row*Width)+Column]:=Base[((Row-1)*Width)+Column]+
     (((1.0-WY)*(((1.0-WX)*Positions[(((Y0*Grid)+X0)*Width)+Column])+(WX*Positions[(((Y0*Grid)+X1)*Width)+Column])))+
      (WY*(((1.0-WX)*Positions[(((Y1*Grid)+X0)*Width)+Column])+(WX*Positions[(((Y1*Grid)+X1)*Width)+Column]))));
  end;
 end;
 State:=LN(Backbone+'ln_pre','v.pre_ln',State);

 // Full bidirectional attention includes the class token and preserves the per-image patch ordering.
 for Block:=0 to Layers-1 do begin
  HF:=((Backbone+'layers.')+IntToStr(Block))+'.';
  GG:=('v.blk.'+IntToStr(Block))+'.';
  Base:=LN(HF+'ln_1',GG+'ln1',State);
  Q:=Linear(HF+'self_attn.q_proj',GG+'attn_q',Base,Width);
  K:=Linear(HF+'self_attn.k_proj',GG+'attn_k',Base,Width);
  V:=Linear(HF+'self_attn.v_proj',GG+'attn_v',Base,Width);
  Rotate(Q,K,PosX,PosY,Width,Heads);
  Branch:=HeartAttention(Q,K,V,Width,Width,Width div Heads,Rows,0,false);
  Branch:=Linear(HF+'self_attn.out_proj',GG+'attn_out',Branch,Width);
  Scale:=aWeights.Read(Name(HF+'ls_1.gamma',GG+'ls1.weight'));
  Residual(Branch,Scale);

  Base:=LN(HF+'ln_2',GG+'ln2',State);
  Branch:=Linear(HF+'mlp.c_fc',GG+'ffn_up',Base,Width);
  ProjectorWidth:=length(Branch) div Rows;
  Activate(Branch);
  Branch:=Linear(HF+'mlp.c_proj',GG+'ffn_down',Branch,ProjectorWidth);
  Residual(Branch,aWeights.Read(Name(HF+'ls_2.gamma',GG+'ls2.weight')));
 end;

 // Adjacent groups of four patches project into one language embedding in image raster order.
 Base:=copy(State,Width,length(State)-Width);
 Branch:=Linear(Visual+'proj_in','mm.1',Base,(Merge*Merge)*Width);
 Activate(Branch);
 ProjectorWidth:=length(Branch) div (result.Height*result.Width);
 result.Values:=Linear(Visual+'proj_out','mm.2',Branch,ProjectorWidth);

end;

end.
