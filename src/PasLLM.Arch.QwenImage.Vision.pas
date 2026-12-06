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
unit PasLLM.Arch.QwenImage.Vision;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Arch.Language,PasLLM.Arch.QwenImage.Layers,PasLLM.Arch.ACEStep.Condition.Layers;

type TPasLLMQwenImageVision=class(TPasLLMQwenImageComponent)
      private
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fFeedWidth:TPasLLMInt32;
       fOutputWidth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fPatch:TPasLLMInt32;
       fTemporal:TPasLLMInt32;
       fMerge:TPasLLMInt32;
       fWindow:TPasLLMInt32;
       fThird:boolean;
       fTableSide:TPasLLMInt32;
       fDeepLayers:TPasLLMInt32DynamicArray;
       fPrefix:string;
       fFull:TPasLLMUInt8DynamicArray;
       fMean:array[0..2] of TPasLLMFloat;
       fStd:array[0..2] of TPasLLMFloat;
       fMinPixels:TPasLLMInt64;
       fMaxPixels:TPasLLMInt64;
       function Patches(const aSource:TPasLLMImagePixels;out aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure Norm(var aValues:TPasLLMFloatDynamicArray;const aPrefix:string;const aWidth:TPasLLMInt32);
       function Merge(const aStates:TPasLLMFloatDynamicArray;const aDeep:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure Block(const aLayer:TPasLLMInt32;const aWindows:TPasLLMInt32DynamicArray;
                       const aRotary:TPasLLMFloatDynamicArray;var aStates:TPasLLMFloatDynamicArray);
      public
       constructor Create(const aDirectory,aProcessorFile:string;const aOps:TPasLLMCondLayers);
       function Encode(const aSource:TPasLLMImagePixels):TPasLLMLanguageImageTokens; overload;
       function Encode(const aSource:TPasLLMImagePixels;out aDeep:TPasLLMFloatDynamicArrayDynamicArray):TPasLLMLanguageImageTokens; overload;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Backend.CPU,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Arch.QwenHybrid.Vision;

constructor TPasLLMQwenImageVision.Create(const aDirectory,aProcessorFile:string;const aOps:TPasLLMCondLayers);
var Root:TPasJSONItem;
    Config,Size:TPasJSONItemObject;
    Items:TPasJSONItemArray;
    Index,Layer,Window,Table:TPasLLMInt32;

 function ReadJSON(const aPath:string):TPasJSONItem;
 var Stream:TFileStream;
 begin

  Stream:=TFileStream.Create(aPath,fmOpenRead or fmShareDenyWrite);
  try
   result:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  finally
   FreeAndNil(Stream);
  end;

 end;

 function Dimension(const aName:string;const aMaximum:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin

  Value:=TPasJSON.GetInt64(Config.Properties[aName],0);
  if (Value<=0) or (Value>aMaximum) then begin
   raise EReadError.Create('Invalid Qwen2.5-VL vision dimension '+aName);
  end;
  result:=Value;

 end;

begin

 inherited Create(aDirectory,aOps,'model');

 Root:=ReadJSON(IncludeTrailingPathDelimiter(aDirectory)+'config.json');
 try
  Config:=(Root as TPasJSONItemObject).Properties['vision_config'] as TPasJSONItemObject;
  if not assigned(Config) then begin
   raise EReadError.Create('Missing Qwen2.5-VL vision configuration');
  end;
  fWidth:=Dimension('hidden_size',32768);
  fDepth:=Dimension('depth',1024);
  fFeedWidth:=Dimension('intermediate_size',131072);
  fOutputWidth:=Dimension('out_hidden_size',32768);
  fHeads:=Dimension('num_heads',256);
  fPatch:=Dimension('patch_size',64);
  fTemporal:=Dimension('temporal_patch_size',16);
  fMerge:=Dimension('spatial_merge_size',8);
  fThird:=TPasJSON.GetString(Config.Properties['model_type'])='qwen3_vl';
  if ((fWidth mod (4*fHeads))<>0) or ((fWidth div fHeads)>512) or (Dimension('in_channels',4)<>3) then begin
   raise EReadError.Create('Unsupported Qwen vision patch or attention configuration');
  end;

  SetLength(fFull,fDepth);
  if fThird then begin
   Table:=Dimension('num_position_embeddings',65536);
   fTableSide:=round(sqrt(Table));
   if (sqr(fTableSide)<>Table) or (TPasJSON.GetString(Config.Properties['hidden_act'])<>'gelu_pytorch_tanh') then begin
    raise EReadError.Create('Unsupported Qwen3-VL position table or feed-forward activation');
   end;
   fWindow:=high(TPasLLMInt32) div 2;
   FillChar(fFull[0],length(fFull),1);
   Items:=Config.Properties['deepstack_visual_indexes'] as TPasJSONItemArray;
  end else begin
   Window:=Dimension('window_size',4096);
   fWindow:=Window div (fMerge*fPatch);
   if (fWindow<1) or (TPasJSON.GetString(Config.Properties['hidden_act'],'silu')<>'silu') then begin
    raise EReadError.Create('Unsupported Qwen2.5-VL window or feed-forward activation');
   end;
   Items:=Config.Properties['fullatt_block_indexes'] as TPasJSONItemArray;
  end;
  if not assigned(Items) then begin
   raise EReadError.Create('Missing Qwen vision layer indices');
  end;
  if fThird then begin
   SetLength(fDeepLayers,Items.Count);
  end;
  for Index:=0 to Items.Count-1 do begin
   Layer:=TPasJSON.GetInt64(Items.Items[Index],-1);
   if (Layer<0) or (Layer>=fDepth) then begin
    raise EReadError.Create('Invalid Qwen2.5-VL full-attention layer');
   end;
   if fThird then begin
    fDeepLayers[Index]:=Layer;
   end else begin
    fFull[Layer]:=1;
   end;
  end;
 finally
  FreeAndNil(Root);
 end;

 Root:=ReadJSON(aProcessorFile);
 try
  Config:=Root as TPasJSONItemObject;
  if Config.Properties['image_processor'] is TPasJSONItemObject then begin
   Config:=Config.Properties['image_processor'] as TPasJSONItemObject;
  end;
  fMinPixels:=56*56;
  fMaxPixels:=28*28*1280;
  Size:=Config.Properties['size'] as TPasJSONItemObject;
  if assigned(Size) then begin
   fMinPixels:=TPasJSON.GetInt64(Size.Properties['shortest_edge'],fMinPixels);
   fMaxPixels:=TPasJSON.GetInt64(Size.Properties['longest_edge'],fMaxPixels);
  end;
  fMinPixels:=TPasJSON.GetInt64(Config.Properties['min_pixels'],fMinPixels);
  fMaxPixels:=TPasJSON.GetInt64(Config.Properties['max_pixels'],fMaxPixels);
  if (fMinPixels<1) or (fMaxPixels<fMinPixels) or (fMaxPixels>high(TPasLLMInt32)) then begin
   raise EReadError.Create('Invalid Qwen2.5-VL image processor pixel limits');
  end;
  Items:=Config.Properties['image_mean'] as TPasJSONItemArray;
  if (not assigned(Items)) or (Items.Count<>3) then begin
   raise EReadError.Create('Missing Qwen2.5-VL processor RGB means');
  end;
  for Index:=0 to 2 do begin
   fMean[Index]:=TPasJSON.GetNumber(Items.Items[Index]);
  end;
  Items:=Config.Properties['image_std'] as TPasJSONItemArray;
  if (not assigned(Items)) or (Items.Count<>3) then begin
   raise EReadError.Create('Missing Qwen2.5-VL processor RGB standard deviations');
  end;
  for Index:=0 to 2 do begin
   fStd[Index]:=TPasJSON.GetNumber(Items.Items[Index]);
   if fStd[Index]<=0 then begin
    raise EReadError.Create('Invalid Qwen2.5-VL processor RGB standard deviation');
   end;
  end;
 finally
  FreeAndNil(Root);
 end;

 fPrefix:='visual.';
 if not assigned(fWeights.Find(fPrefix+'patch_embed.proj.weight')) then begin
  fPrefix:='model.visual.';
 end;

end;

function TPasLLMQwenImageVision.Patches(const aSource:TPasLLMImagePixels;out aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Image:TPasLLMLanguageImage;
    RGB:TPasLLMUInt8DynamicArray;
    Batch,Weight,Output,Bias,Table:TPasLLMFloatDynamicArray;
    X,Y,Pixel,Factor,Cell,Patch,Frame,Channel,DX,DY,Input,Index,First,Count,Row,Size:TPasLLMInt32;
    Ratio:TPasLLMDouble;
    TX,TY:TPasLLMFloat;
    L,T,R,B:TPasLLMInt32;
    TL,TR,BL,BR:TPasLLMFloat;
begin

 aSource.Validate;
 if (max(aSource.Height,aSource.Width)/min(aSource.Height,aSource.Width))>200 then begin
  raise EPasLLMImage.Create('Qwen2.5-VL reference exceeds the processor aspect ratio');
 end;
 Factor:=fPatch*fMerge;
 aHeight:=round(aSource.Height/Factor)*Factor;
 aWidth:=round(aSource.Width/Factor)*Factor;
 if (TPasLLMInt64(aHeight)*aWidth)>fMaxPixels then begin
  Ratio:=sqrt((TPasLLMDouble(aSource.Height)*aSource.Width)/fMaxPixels);
  aHeight:=max(Factor,floor((aSource.Height/Ratio)/Factor)*Factor);
  aWidth:=max(Factor,floor((aSource.Width/Ratio)/Factor)*Factor);
 end else if (TPasLLMInt64(aHeight)*aWidth)<fMinPixels then begin
  Ratio:=sqrt(fMinPixels/(TPasLLMDouble(aSource.Height)*aSource.Width));
  aHeight:=ceil((aSource.Height*Ratio)/Factor)*Factor;
  aWidth:=ceil((aSource.Width*Ratio)/Factor)*Factor;
 end;

 Image.Width:=aSource.Width;
 Image.Height:=aSource.Height;
 SetLength(Image.RGB,PasLLMImageValueCount(Image.Width,Image.Height,3,1));
 for Pixel:=0 to (length(Image.RGB) div 3)-1 do begin
  if fThird then begin
   // Qwen-Image-2.1 composites a copy over white only for the vision branch.
   for Channel:=0 to 2 do begin
    Image.RGB[(Pixel*3)+Channel]:=255-(((255-aSource.RGBA[(Pixel*4)+Channel])*aSource.RGBA[(Pixel*4)+3]+127) div 255);
   end;
  end else begin
   Move(aSource.RGBA[Pixel*4],Image.RGB[Pixel*3],3);
  end;
 end;
 RGB:=PasLLMResizeRGB(Image,aWidth,aHeight,true);
 aWidth:=aWidth div fPatch;
 aHeight:=aHeight div fPatch;

 // The processor arranges patches by merged cell, then repeats each still frame through the temporal kernel.
 Size:=3*fTemporal*fPatch*fPatch;
 Weight:=Tensor(fPrefix+'patch_embed.proj.weight',[fWidth,3,fTemporal,fPatch,fPatch]).ReadAsFloats;
 Bias:=nil;
 Table:=nil;
 if fThird then begin
  Bias:=Tensor(fPrefix+'patch_embed.proj.bias',[fWidth]).ReadAsFloats;
  Table:=Tensor(fPrefix+'pos_embed.weight',[sqr(fTableSide),fWidth]).ReadAsFloats;
 end;
 result:=nil;
 SetLength(result,PasLLMImageValueCount(aWidth,aHeight,fWidth,SizeOf(TPasLLMFloat)));
 First:=0;
 while First<aHeight*aWidth do begin
  Count:=min(128,(aHeight*aWidth)-First);
  SetLength(Batch,Count*Size);
  Index:=0;
  for Row:=First to First+Count-1 do begin
   Cell:=Row div (fMerge*fMerge);
   Patch:=Row mod (fMerge*fMerge);
   X:=(((Cell mod (aWidth div fMerge))*fMerge)+(Patch mod fMerge))*fPatch;
   Y:=(((Cell div (aWidth div fMerge))*fMerge)+(Patch div fMerge))*fPatch;
   for Channel:=0 to 2 do begin
    for Frame:=0 to fTemporal-1 do begin
     for DY:=0 to fPatch-1 do begin
      Input:=(((Y+DY)*(aWidth*fPatch))+X)*3+Channel;
      for DX:=0 to fPatch-1 do begin
       Batch[Index]:=((RGB[Input+(DX*3)]/255.0)-fMean[Channel])/fStd[Channel];
       inc(Index);
      end;
     end;
    end;
   end;
  end;
  Output:=HeartProject(fOps,Batch,Weight,Size);
  Move(Output[0],result[First*fWidth],length(Output)*SizeOf(TPasLLMFloat));
  inc(First,Count);
 end;

 // Qwen3-VL adds a learned position table with aligned-corner bilinear interpolation.
 if fThird then begin
  for Row:=0 to (aWidth*aHeight)-1 do begin
   Cell:=Row div (fMerge*fMerge);
   Patch:=Row mod (fMerge*fMerge);
   X:=((Cell mod (aWidth div fMerge))*fMerge)+(Patch mod fMerge);
   Y:=((Cell div (aWidth div fMerge))*fMerge)+(Patch div fMerge);
   TX:=(X*(fTableSide-1))/max(aWidth-1,1);
   TY:=(Y*(fTableSide-1))/max(aHeight-1,1);
   L:=floor(TX);
   T:=floor(TY);
   R:=min(L+1,fTableSide-1);
   B:=min(T+1,fTableSide-1);
   TX:=TX-L;
   TY:=TY-T;
   TL:=(1-TX)*(1-TY);
   TR:=TX*(1-TY);
   BL:=(1-TX)*TY;
   BR:=TX*TY;
   for Index:=0 to fWidth-1 do begin
    Input:=(Row*fWidth)+Index;
    result[Input]:=result[Input]+Bias[Index]+(TL*Table[((T*fTableSide+L)*fWidth)+Index])+
                   (TR*Table[((T*fTableSide+R)*fWidth)+Index])+(BL*Table[((B*fTableSide+L)*fWidth)+Index])+
                   (BR*Table[((B*fTableSide+R)*fWidth)+Index]);
   end;
  end;
 end;

end;

procedure TPasLLMQwenImageVision.Norm(var aValues:TPasLLMFloatDynamicArray;const aPrefix:string;const aWidth:TPasLLMInt32);
var Weight,Bias:TPasLLMFloatDynamicArray;
    Row,Offset,Column:TPasLLMInt32;
    Mean,Variance,Scale:TPasLLMDouble;
begin

 Weight:=Tensor(aPrefix+'.weight',[aWidth]).ReadAsFloats;
 if not fThird then begin
  RMSNorm(aValues,Weight);
  exit;
 end;
 Bias:=Tensor(aPrefix+'.bias',[aWidth]).ReadAsFloats;
 for Row:=0 to (length(aValues) div aWidth)-1 do begin
  Offset:=Row*aWidth;
  Mean:=0.0;
  for Column:=0 to aWidth-1 do begin
   Mean:=Mean+aValues[Offset+Column];
  end;
  Mean:=Mean/aWidth;
  Variance:=0.0;
  for Column:=0 to aWidth-1 do begin
   Variance:=Variance+sqr(aValues[Offset+Column]-Mean);
  end;
  Scale:=1.0/sqrt((Variance/aWidth)+1e-6);
  for Column:=0 to aWidth-1 do begin
   aValues[Offset+Column]:=((aValues[Offset+Column]-Mean)*Scale*Weight[Column])+Bias[Column];
  end;
 end;

end;

function TPasLLMQwenImageVision.Merge(const aStates:TPasLLMFloatDynamicArray;const aDeep:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Prefix:string;
    Width,Index:TPasLLMInt32;
begin

 Width:=fWidth*fMerge*fMerge;
 result:=copy(aStates);
 if fThird then begin
  if aDeep>=0 then begin
   Prefix:=fPrefix+'deepstack_merger_list.'+IntToStr(aDeep)+'.';
   Norm(result,Prefix+'norm',Width);
  end else begin
   Prefix:=fPrefix+'merger.';
   Norm(result,Prefix+'norm',fWidth);
  end;
  result:=Linear(Prefix+'linear_fc1',result,Width,Width);
 end else begin
  Prefix:=fPrefix+'merger.';
  Norm(result,Prefix+'ln_q',fWidth);
  result:=Linear(Prefix+'mlp.0',result,Width,Width);
 end;
 for Index:=0 to high(result) do begin
  result[Index]:=PasLLMVisionGELU(result[Index]);
 end;
 if fThird then begin
  result:=Linear(Prefix+'linear_fc2',result,Width,fOutputWidth);
 end else begin
  result:=Linear(Prefix+'mlp.2',result,Width,fOutputWidth);
 end;

end;

procedure TPasLLMQwenImageVision.Block(const aLayer:TPasLLMInt32;const aWindows:TPasLLMInt32DynamicArray;
                                       const aRotary:TPasLLMFloatDynamicArray;var aStates:TPasLLMFloatDynamicArray);
var Prefix:string;
    State,QKV,Q,K,V,Attention,Window,FF,Gate:TPasLLMFloatDynamicArray;
    HeadSize,Offset,Count,Index,Row,Head,PairIndex,Band,First,Last:TPasLLMInt32;
    C,S:TPasLLMFloat;

 procedure RotatePair(var aVector:TPasLLMFloatDynamicArray;const aOffset,aOther:TPasLLMInt32);
 var X,Y:TPasLLMFloat;
 begin

  X:=aVector[aOffset];
  Y:=aVector[aOther];
  aVector[aOffset]:=(X*C)-(Y*S);
  aVector[aOther]:=(Y*C)+(X*S);

 end;

begin

 Prefix:=fPrefix+'blocks.'+IntToStr(aLayer)+'.';
 State:=copy(aStates);
 Norm(State,Prefix+'norm1',fWidth);
 QKV:=Linear(Prefix+'attn.qkv',State,fWidth,3*fWidth);
 HeadSize:=fWidth div fHeads;
 SetLength(Q,length(State));
 SetLength(K,length(State));
 SetLength(V,length(State));
 for Row:=0 to (length(State) div fWidth)-1 do begin
  Offset:=Row*fWidth;
  Move(QKV[3*Offset],Q[Offset],fWidth*SizeOf(TPasLLMFloat));
  Move(QKV[(3*Offset)+fWidth],K[Offset],fWidth*SizeOf(TPasLLMFloat));
  Move(QKV[(3*Offset)+(2*fWidth)],V[Offset],fWidth*SizeOf(TPasLLMFloat));
  for Head:=0 to fHeads-1 do begin
   for PairIndex:=0 to (HeadSize div 2)-1 do begin
    Band:=(Row*HeadSize)+(2*PairIndex);
    C:=aRotary[Band];
    S:=aRotary[Band+1];
    Index:=Offset+(Head*HeadSize)+PairIndex;
    RotatePair(Q,Index,Index+(HeadSize div 2));
    RotatePair(K,Index,Index+(HeadSize div 2));
   end;
  end;
 end;
 QKV:=nil;

 // Window-local blocks share the reordered patch layout with the full-image blocks.
 if fFull[aLayer]<>0 then begin
  Attention:=Attend(Q,K,V,fWidth,HeadSize);
 end else begin
  SetLength(Attention,length(State));
  First:=0;
  for Index:=0 to high(aWindows) do begin
   Last:=aWindows[Index]*fWidth;
   Count:=Last-First;
   Window:=Attend(copy(Q,First,Count),copy(K,First,Count),copy(V,First,Count),fWidth,HeadSize);
   Move(Window[0],Attention[First],Count*SizeOf(TPasLLMFloat));
   First:=Last;
  end;
 end;
 State:=Linear(Prefix+'attn.proj',Attention,fWidth,fWidth);
 for Index:=0 to high(aStates) do begin
  aStates[Index]:=aStates[Index]+State[Index];
 end;

 State:=copy(aStates);
 Norm(State,Prefix+'norm2',fWidth);
 if fThird then begin
  FF:=Linear(Prefix+'mlp.linear_fc1',State,fWidth,fFeedWidth);
  for Index:=0 to high(FF) do begin
   FF[Index]:=GELU(FF[Index]);
  end;
  State:=Linear(Prefix+'mlp.linear_fc2',FF,fFeedWidth,fWidth);
 end else begin
  FF:=Linear(Prefix+'mlp.up_proj',State,fWidth,fFeedWidth);
  Gate:=Linear(Prefix+'mlp.gate_proj',State,fWidth,fFeedWidth);
  SiLU(Gate);
  for Index:=0 to high(FF) do begin
   FF[Index]:=FF[Index]*Gate[Index];
  end;
  State:=Linear(Prefix+'mlp.down_proj',FF,fFeedWidth,fWidth);
 end;
 for Index:=0 to high(aStates) do begin
  aStates[Index]:=aStates[Index]+State[Index];
 end;

end;

function TPasLLMQwenImageVision.Encode(const aSource:TPasLLMImagePixels):TPasLLMLanguageImageTokens;
var Deep:TPasLLMFloatDynamicArrayDynamicArray;
begin
 result:=Encode(aSource,Deep);
end;

function TPasLLMQwenImageVision.Encode(const aSource:TPasLLMImagePixels;out aDeep:TPasLLMFloatDynamicArrayDynamicArray):TPasLLMLanguageImageTokens;
var Embeddings,States,Rotary:TPasLLMFloatDynamicArray;
    Cells,Windows:TPasLLMInt32DynamicArray;
    Width,Height,GroupSize,HeadSize,Left,Top,X,Y,Cell,Patch,ImageX,ImageY,Row,Index,PairIndex,Coord,Count,Deep:TPasLLMInt32;
    Phase:TPasLLMDouble;
begin

 Embeddings:=Patches(aSource,Width,Height);
 result:=Default(TPasLLMLanguageImageTokens);
 result.Width:=Width div fMerge;
 result.Height:=Height div fMerge;
 GroupSize:=fMerge*fMerge;
 HeadSize:=fWidth div fHeads;

 SetLength(Cells,result.Width*result.Height);
 SetLength(States,length(Embeddings));
 SetLength(Rotary,Width*Height*HeadSize);
 Windows:=nil;
 Cell:=0;
 Top:=0;
 while Top<result.Height do begin
  Left:=0;
  while Left<result.Width do begin
   for Y:=Top to min(Top+fWindow,result.Height)-1 do begin
    for X:=Left to min(Left+fWindow,result.Width)-1 do begin
     Cells[Cell]:=(Y*result.Width)+X;
     Move(Embeddings[Cells[Cell]*GroupSize*fWidth],States[Cell*GroupSize*fWidth],GroupSize*fWidth*SizeOf(TPasLLMFloat));
     for Patch:=0 to GroupSize-1 do begin
      Row:=(Cell*GroupSize)+Patch;
      ImageX:=(X*fMerge)+(Patch mod fMerge);
      ImageY:=(Y*fMerge)+(Patch div fMerge);
      for PairIndex:=0 to (HeadSize div 2)-1 do begin
       if PairIndex<(HeadSize div 4) then begin
        Coord:=ImageY;
       end else begin
        Coord:=ImageX;
       end;
       Phase:=Coord*power(10000.0,(-4.0*(PairIndex mod (HeadSize div 4)))/HeadSize);
       Index:=(Row*HeadSize)+(2*PairIndex);
       Rotary[Index]:=cos(Phase);
       Rotary[Index+1]:=sin(Phase);
      end;
     end;
     inc(Cell);
    end;
   end;
   Count:=length(Windows);
   SetLength(Windows,Count+1);
   Windows[Count]:=Cell*GroupSize;
   inc(Left,fWindow);
  end;
  inc(Top,fWindow);
 end;
 Embeddings:=nil;

 SetLength(aDeep,length(fDeepLayers));
 for Index:=0 to fDepth-1 do begin
  Block(Index,Windows,Rotary,States);
  for Deep:=0 to high(fDeepLayers) do begin
   if fDeepLayers[Deep]=Index then begin
    // Qwen3-VL uses raster order through all global blocks.
    aDeep[Deep]:=Merge(States,Deep);
   end;
  end;
 end;
 States:=Merge(States,-1);

 // Restore raster order for the visual placeholders in the language prompt.
 SetLength(result.Values,length(States));
 for Cell:=0 to high(Cells) do begin
  Move(States[Cell*fOutputWidth],result.Values[Cells[Cell]*fOutputWidth],fOutputWidth*SizeOf(TPasLLMFloat));
 end;

end;

end.
