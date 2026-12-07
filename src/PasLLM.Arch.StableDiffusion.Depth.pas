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
unit PasLLM.Arch.StableDiffusion.Depth;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Image,PasLLM.Arch.StableDiffusion.Layers;

type { TPasLLMStableDiffusionDepthEstimator }
     TPasLLMStableDiffusionDepthEstimator=class(TPasLLMStableDiffusionLayers)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
      private
       fSize:TPasLLMInt32;
       fStem:TPasLLMInt32;
       fHidden:TPasLLMInt32;
       fIntermediate:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fFusion:TPasLLMInt32;
       fDepths:TPasLLMInt32DynamicArray;
       fChannels:TPasLLMInt32DynamicArray;
       fNeck:TPasLLMInt32DynamicArray;
       fReadout:TPasLLMInt32DynamicArray;
       fEpsilon:TPasLLMFloat;
       fRescale:TPasLLMFloat;
       fMean:array[0..2] of TPasLLMFloat;
       fStd:array[0..2] of TPasLLMFloat;
       procedure LoadConfig(const aDirectory:string);
       function Backbone(const aImage:TFeatureMap;out aEarly,aMiddle:TFeatureMap):TFeatureMap;
       function Reassemble(const aTokens:TFeatureMap;const aGrid,aStage:TPasLLMInt32):TFeatureMap;
       function FusionResidual(const aInput:TFeatureMap;const aName:string):TFeatureMap;
       class function Bilinear(const aInput:TFeatureMap;const aWidth,aHeight:TPasLLMInt32;const aAlignCorners:boolean):TFeatureMap; static;
       class procedure Add(var aTarget:TFeatureMap;const aBranch:TFeatureMap); static;
       class procedure ReLU(var aTensor:TFeatureMap); static;
       class procedure GELU(var aTensor:TFeatureMap); static;
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil);
       destructor Destroy; override;
       function Estimate(const aSource:TPasLLMImagePixels;out aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Image.Resize,PasLLM.Arch.QwenHybrid.Vision;

{ TPasLLMStableDiffusionDepthEstimator }

constructor TPasLLMStableDiffusionDepthEstimator.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
begin

 inherited Create;

 LoadConfig(IncludeTrailingPathDelimiter(aDirectory));
 OpenWeights(IncludeTrailingPathDelimiter(aDirectory)+'depth_estimator','model');
 CreateLayers(aPool,aBackend);

end;

destructor TPasLLMStableDiffusionDepthEstimator.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMStableDiffusionDepthEstimator.LoadConfig(const aDirectory:string);
var Config,Block,Size:TPasJSONItemObject;
    Mean,Std:TPasJSONItemArray;
    Index:TPasLLMInt32;

 function ReadObject(const aName:string):TPasJSONItemObject;
 var Stream:TFileStream;
 begin
  Stream:=TFileStream.Create(aDirectory+aName,fmOpenRead or fmShareDenyWrite);
  try
   result:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8) as TPasJSONItemObject;
  finally
   Stream.Free;
  end;
 end;

 function Integers(const aObject:TPasJSONItemObject;const aField:string;const aCount:TPasLLMInt32):TPasLLMInt32DynamicArray;
 var Items:TPasJSONItemArray;
     Index:TPasLLMInt32;
 begin
  result:=nil;
  Items:=aObject.Properties[aField] as TPasJSONItemArray;
  if (not assigned(Items)) or (Items.Count<aCount) then begin
   raise EConvertError.Create('Missing DPT dimensions '+aField);
  end;
  SetLength(result,aCount);
  for Index:=0 to aCount-1 do begin
   result[Index]:=TPasJSON.GetInt64(Items.Items[Index],-1);
  end;
 end;

begin

 Config:=ReadObject('depth_estimator'+PathDelim+'config.json');
 try
  Block:=Config.Properties['backbone_config'] as TPasJSONItemObject;
  if (not assigned(Block)) or (TPasJSON.GetString(Config.Properties['model_type'])<>'dpt') or
     (not TPasJSON.GetBoolean(Config.Properties['is_hybrid'])) or (TPasJSON.GetString(Block.Properties['layer_type'])<>'bottleneck') or
     (TPasJSON.GetString(Block.Properties['global_padding'])<>'SAME') or (not TPasJSON.GetBoolean(Block.Properties['embedding_dynamic_padding'])) or
     (TPasJSON.GetString(Block.Properties['hidden_act'],'relu')<>'relu') or (TPasJSON.GetString(Config.Properties['hidden_act'],'gelu')<>'gelu') or
     (TPasJSON.GetString(Config.Properties['readout_type'])<>'project') or (TPasJSON.GetInt64(Config.Properties['patch_size'],16)<>16) or
     (not TPasJSON.GetBoolean(Config.Properties['qkv_bias'],true)) or (TPasJSON.GetInt64(Config.Properties['head_in_index'],-1)<>-1) or
     (TPasJSON.GetInt64(Block.Properties['num_channels'],3)<>3) or (TPasJSON.GetInt64(Block.Properties['output_stride'],32)<16) or
     (TPasJSON.GetNumber(Block.Properties['width_factor'],1.0)<>1.0) or
     TPasJSON.GetBoolean(Config.Properties['use_batch_norm_in_fusion_residual']) or TPasJSON.GetBoolean(Config.Properties['add_projection']) then begin
   raise EConvertError.Create('Expected the SD2 hybrid DPT with a BiT bottleneck backbone');
  end;

  fSize:=TPasJSON.GetInt64(Config.Properties['image_size'],384);
  fHidden:=TPasJSON.GetInt64(Config.Properties['hidden_size'],768);
  fIntermediate:=TPasJSON.GetInt64(Config.Properties['intermediate_size'],3072);
  fDepth:=TPasJSON.GetInt64(Config.Properties['num_hidden_layers'],12);
  fHeads:=TPasJSON.GetInt64(Config.Properties['num_attention_heads'],12);
  fEpsilon:=TPasJSON.GetNumber(Config.Properties['layer_norm_eps'],1.0e-12);
  fFusion:=TPasJSON.GetInt64(Config.Properties['fusion_hidden_size'],256);
  fStem:=TPasJSON.GetInt64(Block.Properties['embedding_size'],64);
  fGroups:=TPasJSON.GetInt64(Block.Properties['num_groups'],32);
  fDepths:=Integers(Block,'depths',3);
  fChannels:=Integers(Block,'hidden_sizes',3);
  fNeck:=Integers(Config,'neck_hidden_sizes',4);
  fReadout:=Integers(Config,'backbone_out_indices',4);

  if (fSize<=0) or ((fSize mod 32)<>0) or (fHeads<=0) or (fHidden<=0) or ((fHidden mod fHeads)<>0) or
     (fDepth<=0) or (fIntermediate<=0) or (fFusion<2) or (fEpsilon<=0) or (fGroups<=0) or
     (fStem<=0) or ((fStem mod fGroups)<>0) or (fReadout[2]<0) or (fReadout[3]<=fReadout[2]) or (fReadout[3]>=fDepth) or
     (fNeck[0]<>fChannels[0]) or (fNeck[1]<>fChannels[1]) or (fNeck[2]<=0) or (fNeck[3]<=0) then begin
   raise EConvertError.Create('Invalid DPT dimensions or feature levels');
  end;

  for Index:=0 to 2 do begin
   if (fChannels[Index]<=0) or ((fChannels[Index] mod fGroups)<>0) or (fDepths[Index]<=0) then begin
    raise EConvertError.Create('Invalid DPT BiT channel or layer count');
   end;
  end;
 finally
  Config.Free;
 end;

 Config:=ReadObject('feature_extractor'+PathDelim+'preprocessor_config.json');
 try
  Size:=Config.Properties['size'] as TPasJSONItemObject;
  Mean:=Config.Properties['image_mean'] as TPasJSONItemArray;
  Std:=Config.Properties['image_std'] as TPasJSONItemArray;
  if (not assigned(Size)) or (TPasJSON.GetInt64(Size.Properties['width'])<>fSize) or
     (TPasJSON.GetInt64(Size.Properties['height'])<>fSize) or (not assigned(Mean)) or (Mean.Count<>3) or
     (not assigned(Std)) or (Std.Count<>3) or (TPasJSON.GetInt64(Config.Properties['resample'],2)<>2) or
     TPasJSON.GetBoolean(Config.Properties['keep_aspect_ratio']) or (not TPasJSON.GetBoolean(Config.Properties['do_rescale'],true)) or
     (not TPasJSON.GetBoolean(Config.Properties['do_resize'],true)) or (not TPasJSON.GetBoolean(Config.Properties['do_normalize'],true)) then begin
   raise EConvertError.Create('Expected square bilinear DPT RGB preprocessing');
  end;
  fRescale:=TPasJSON.GetNumber(Config.Properties['rescale_factor'],1/255.0);
  for Index:=0 to 2 do begin
   fMean[Index]:=TPasJSON.GetNumber(Mean.Items[Index]);
   fStd[Index]:=TPasJSON.GetNumber(Std.Items[Index]);
   if fStd[Index]<=0.0 then begin
    raise EConvertError.Create('Invalid DPT input standard deviation');
   end;
  end;
 finally
  Config.Free;
 end;

end;

class procedure TPasLLMStableDiffusionDepthEstimator.Add(var aTarget:TFeatureMap;const aBranch:TFeatureMap);
var Index:TPasLLMInt32;
begin

 if (aTarget.Width<>aBranch.Width) or (aTarget.Height<>aBranch.Height) or (aTarget.Channels<>aBranch.Channels) then begin
  raise EConvertError.Create('Incompatible DPT residual');
 end;
 aTarget.Values:=copy(aTarget.Values);
 for Index:=0 to length(aTarget.Values)-1 do begin
  aTarget.Values[Index]:=aTarget.Values[Index]+aBranch.Values[Index];
 end;

end;

class procedure TPasLLMStableDiffusionDepthEstimator.ReLU(var aTensor:TFeatureMap);
var Index:TPasLLMInt32;
begin

 aTensor.Values:=copy(aTensor.Values);
 for Index:=0 to length(aTensor.Values)-1 do begin
  aTensor.Values[Index]:=max(0.0,aTensor.Values[Index]);
 end;

end;

class procedure TPasLLMStableDiffusionDepthEstimator.GELU(var aTensor:TFeatureMap);
var Index:TPasLLMInt32;
begin

 for Index:=0 to length(aTensor.Values)-1 do begin
  aTensor.Values[Index]:=PasLLMVisionGELU(aTensor.Values[Index]);
 end;

end;

class function TPasLLMStableDiffusionDepthEstimator.Bilinear(const aInput:TFeatureMap;const aWidth,aHeight:TPasLLMInt32;
                                                             const aAlignCorners:boolean):TFeatureMap;
var X,Y,Left,Top,Right,Bottom,Channel,Offset:TPasLLMInt32;
    FX,FY,A,B:TPasLLMFloat;

 function Position(const aIndex,aBefore,aAfter:TPasLLMInt32):TPasLLMFloat;
 begin
  if aAlignCorners then begin
   result:=aIndex*((aBefore-1)/max(1,aAfter-1));
  end else begin
   result:=max(0.0,((aIndex+0.5)*(aBefore/aAfter))-0.5);
  end;
 end;

begin

 result.Width:=aWidth;
 result.Height:=aHeight;
 result.Channels:=aInput.Channels;
 SetLength(result.Values,ElementCount(aWidth,aHeight,result.Channels));

 for Y:=0 to aHeight-1 do begin
  FY:=Position(Y,aInput.Height,aHeight);
  Top:=min(aInput.Height-1,trunc(FY));
  Bottom:=min(Top+1,aInput.Height-1);
  FY:=FY-Top;

  for X:=0 to aWidth-1 do begin
   FX:=Position(X,aInput.Width,aWidth);
   Left:=min(aInput.Width-1,trunc(FX));
   Right:=min(Left+1,aInput.Width-1);
   FX:=FX-Left;
   Offset:=((Y*aWidth)+X)*result.Channels;

   for Channel:=0 to result.Channels-1 do begin
    A:=(1.0-FX)*aInput.Values[(((Top*aInput.Width)+Left)*result.Channels)+Channel]+
       FX*aInput.Values[(((Top*aInput.Width)+Right)*result.Channels)+Channel];
    B:=(1.0-FX)*aInput.Values[(((Bottom*aInput.Width)+Left)*result.Channels)+Channel]+
       FX*aInput.Values[(((Bottom*aInput.Width)+Right)*result.Channels)+Channel];
    result.Values[Offset+Channel]:=((1.0-FY)*A)+(FY*B);
   end;
  end;
 end;

end;

function TPasLLMStableDiffusionDepthEstimator.Backbone(const aImage:TFeatureMap;out aEarly,aMiddle:TFeatureMap):TFeatureMap;
const Base='dpt.embeddings.backbone.bit.';
var Stem,Hidden,Skip:TFeatureMap;
    X,Y,DX,DY,Channel,Target,Origin,Stage,Layer,Stride,Bottle:TPasLLMInt32;
    Prefix:string;
begin

 Stem:=Convolve(aImage,Base+'embedder.convolution',fStem,7,2,false,false,true);
 Stem:=Normalize(Stem,Base+'embedder.norm',1.0e-5);
 ReLU(Stem);

 // The declared image size is divisible by 32. TensorFlow SAME puts the extra max-pool padding on the right and bottom.
 result.Height:=Stem.Height div 2;
 result.Width:=Stem.Width div 2;
 result.Channels:=fStem;
 SetLength(result.Values,ElementCount(result.Width,result.Height,fStem));
 for Y:=0 to result.Height-1 do begin
  for X:=0 to result.Width-1 do begin
   Target:=((Y*result.Width)+X)*fStem;
   for DY:=0 to min(2,Stem.Height-1-(Y*2)) do begin
    for DX:=0 to min(2,Stem.Width-1-(X*2)) do begin
     Origin:=((((Y*2)+DY)*Stem.Width)+(X*2)+DX)*fStem;
     for Channel:=0 to fStem-1 do begin
      result.Values[Target+Channel]:=max(result.Values[Target+Channel],Stem.Values[Origin+Channel]);
     end;
    end;
   end;
  end;
 end;

 for Stage:=0 to 2 do begin
  for Layer:=0 to fDepths[Stage]-1 do begin
   Prefix:=Base+'encoder.stages.'+IntToStr(Stage)+'.layers.'+IntToStr(Layer);
   Stride:=1+ord((Stage>0) and (Layer=0));
   Bottle:=max(8,((fChannels[Stage] div 4+4) div 8)*8);
   if (Bottle*10)<((fChannels[Stage] div 4)*9) then begin
    inc(Bottle,8);
   end;
   if (Bottle mod fGroups)<>0 then begin
    raise EConvertError.Create('DPT BiT bottleneck width is incompatible with its group norm');
   end;

   if Layer=0 then begin
    Skip:=Convolve(result,Prefix+'.downsample.conv',fChannels[Stage],1,Stride,false,false,true);
    Skip:=Normalize(Skip,Prefix+'.downsample.norm',1.0e-5);
   end else begin
    Skip:=result;
   end;

   Hidden:=Convolve(result,Prefix+'.conv1',Bottle,1,1,false,false,true);
   Hidden:=Normalize(Hidden,Prefix+'.norm1',1.0e-5);
   ReLU(Hidden);
   Hidden:=Convolve(Hidden,Prefix+'.conv2',Bottle,3,Stride,false,false,true);
   Hidden:=Normalize(Hidden,Prefix+'.norm2',1.0e-5);
   ReLU(Hidden);
   Hidden:=Convolve(Hidden,Prefix+'.conv3',fChannels[Stage],1,1,false,false,true);
   result:=Normalize(Hidden,Prefix+'.norm3',1.0e-5);
   Add(result,Skip);
   ReLU(result);
  end;

  if Stage=0 then begin
   aEarly:=result;
  end else if Stage=1 then begin
   aMiddle:=result;
  end;
 end;

end;

function TPasLLMStableDiffusionDepthEstimator.Reassemble(const aTokens:TFeatureMap;const aGrid,aStage:TPasLLMInt32):TFeatureMap;
var Joined:TFeatureMap;
    Index:TPasLLMInt32;
    Prefix:string;
begin

 Joined.Width:=aGrid;
 Joined.Height:=aGrid;
 Joined.Channels:=2*fHidden;
 SetLength(Joined.Values,ElementCount(aGrid,aGrid,Joined.Channels));
 for Index:=0 to (aGrid*aGrid)-1 do begin
  Move(aTokens.Values[(Index+1)*fHidden],Joined.Values[Index*Joined.Channels],fHidden*SizeOf(TPasLLMFloat));
  Move(aTokens.Values[0],Joined.Values[(Index*Joined.Channels)+fHidden],fHidden*SizeOf(TPasLLMFloat));
 end;

 Prefix:='neck.reassemble_stage.';
 result:=Convolve(Joined,Prefix+'readout_projects.'+IntToStr(aStage)+'.0',fHidden,1);
 GELU(result);
 Prefix:=Prefix+'layers.'+IntToStr(aStage);
 result:=Convolve(result,Prefix+'.projection',fNeck[aStage],1);
 if aStage=3 then begin
  result:=Convolve(result,Prefix+'.resize',fNeck[aStage],3,2);
 end;

end;

function TPasLLMStableDiffusionDepthEstimator.FusionResidual(const aInput:TFeatureMap;const aName:string):TFeatureMap;
begin

 result:=aInput;
 ReLU(result);
 result:=Convolve(result,aName+'.convolution1',fFusion,3);
 ReLU(result);
 result:=Convolve(result,aName+'.convolution2',fFusion,3);
 Add(result,aInput);

end;

function TPasLLMStableDiffusionDepthEstimator.Estimate(const aSource:TPasLLMImagePixels;out aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Pixels:TPasLLMImagePixels;
    RGB,Hidden,Rows,Branch,Q,K,V,CLS,Residual:TFeatureMap;
    Features:array[0..3] of TFeatureMap;
    Index,Channel,Grid,Layer,Stage:TPasLLMInt32;
    Positional:TPasLLMFloatDynamicArray;
    Prefix:string;
begin

 Pixels:=PasLLMImageResize(aSource,fSize,fSize,false,TPasLLMImageFilter.Bilinear);
 RGB.Width:=fSize;
 RGB.Height:=fSize;
 RGB.Channels:=3;
 SetLength(RGB.Values,ElementCount(fSize,fSize,3));
 for Index:=0 to (fSize*fSize)-1 do begin
  for Channel:=0 to 2 do begin
   RGB.Values[(Index*3)+Channel]:=((Pixels.RGBA[(Index*4)+Channel]*fRescale)-fMean[Channel])/fStd[Channel];
  end;
 end;

 Hidden:=Backbone(RGB,Features[0],Features[1]);
 Hidden:=Convolve(Hidden,'dpt.embeddings.projection',fHidden,1);
 Grid:=fSize div 16;
 Rows.Width:=(Grid*Grid)+1;
 Rows.Height:=1;
 Rows.Channels:=fHidden;
 Rows.Values:=Parameter('dpt.embeddings.position_embeddings',[1,Rows.Width,fHidden]);
 CLS.Values:=Parameter('dpt.embeddings.cls_token',[1,1,fHidden]);
 for Index:=0 to fHidden-1 do begin
  Rows.Values[Index]:=Rows.Values[Index]+CLS.Values[Index];
 end;
 for Index:=0 to length(Hidden.Values)-1 do begin
  Rows.Values[fHidden+Index]:=Rows.Values[fHidden+Index]+Hidden.Values[Index];
 end;

 // DPT retains two BiT residual maps and the selected unnormalized ViT layer outputs.
 for Layer:=0 to fDepth-1 do begin
  Prefix:='dpt.encoder.layer.'+IntToStr(Layer);
  Branch:=RowNorm(Rows,Prefix+'.layernorm_before',fEpsilon);
  Q:=Convolve(Branch,Prefix+'.attention.attention.query',fHidden,1);
  K:=Convolve(Branch,Prefix+'.attention.attention.key',fHidden,1);
  V:=Convolve(Branch,Prefix+'.attention.attention.value',fHidden,1);
  Branch:=AttentionRows(Q,K,V,fHeads);
  Branch:=Convolve(Branch,Prefix+'.attention.output.dense',fHidden,1);
  Add(Rows,Branch);

  Branch:=RowNorm(Rows,Prefix+'.layernorm_after',fEpsilon);
  Branch:=Convolve(Branch,Prefix+'.intermediate.dense',fIntermediate,1);
  GELU(Branch);
  Branch:=Convolve(Branch,Prefix+'.output.dense',fHidden,1);
  Add(Rows,Branch);

  for Stage:=2 to 3 do begin
   if Layer=fReadout[Stage] then begin
    Features[Stage]:=Reassemble(Rows,Grid,Stage);
   end;
  end;
 end;

 for Stage:=3 downto 0 do begin
  Residual:=Convolve(Features[Stage],'neck.convs.'+IntToStr(Stage),fFusion,3,1,false);
  Prefix:='neck.fusion_stage.layers.'+IntToStr(3-Stage);
  if Stage=3 then begin
   Hidden:=Residual;
  end else begin
   if (Residual.Width<>Hidden.Width) or (Residual.Height<>Hidden.Height) then begin
    Residual:=Bilinear(Residual,Hidden.Width,Hidden.Height,false);
   end;
   Residual:=FusionResidual(Residual,Prefix+'.residual_layer1');
   Add(Hidden,Residual);
  end;

  Hidden:=FusionResidual(Hidden,Prefix+'.residual_layer2');
  Hidden:=Bilinear(Hidden,2*Hidden.Width,2*Hidden.Height,true);
  Hidden:=Convolve(Hidden,Prefix+'.projection',fFusion,1);
 end;

 Hidden:=Convolve(Hidden,'head.head.0',fFusion div 2,3);
 Hidden:=Bilinear(Hidden,2*Hidden.Width,2*Hidden.Height,true);
 Hidden:=Convolve(Hidden,'head.head.2',32,3);
 ReLU(Hidden);
 Hidden:=Convolve(Hidden,'head.head.4',1,1);
 ReLU(Hidden);

 aWidth:=Hidden.Width;
 aHeight:=Hidden.Height;
 result:=Hidden.Values;

end;

end.
