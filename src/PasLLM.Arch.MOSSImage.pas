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
unit PasLLM.Arch.MOSSImage;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Image;

type TPasLLMMOSSItemKind=(ObjectItem,CharacterItem,TextItem);
     TPasLLMMOSSCanvas=(Unspecified,Single,MultiPanel,Collage);
     TPasLLMMOSSLayoutItem=record
      Kind:TPasLLMMOSSItemKind;
      Caption,Text:TPasLLMUTF8String;
      Tags,Palette:TPasLLMUTF8StringDynamicArray;
      Left,Top,Right,Bottom:TPasLLMDouble;
     end;

     TPasLLMMOSSLayout=record
      Width,Height:TPasLLMInt32;
      Caption:TPasLLMUTF8String;
      Canvas:TPasLLMMOSSCanvas;
      Meta,Palette:TPasLLMUTF8StringDynamicArray;
      Items:array of TPasLLMMOSSLayoutItem;
      function Prompt:TPasLLMUTF8String;
     end;

     TPasLLMMOSSCondition=record
      Values:TPasLLMFloatDynamicArray;
      Mask:TPasLLMInt32DynamicArray;
     end;

     { TPasLLMMOSSImage }
     TPasLLMMOSSImage=class
      private
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fOps:TPasLLMCondLayers;
       fWidth,fFeed,fDepth,fText,fFreq,fChannels:TPasLLMInt32;
       fBase:TPasLLMFloat;
       function Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
       function Norm(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Angles(const aGridWidth,aGridHeight,aText:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Attention(const aName:string;const aQ,aK,aV,aRoPE:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       procedure RefineText(var aInput:TPasLLMFloatDynamicArray;const aRoPE:TPasLLMFloatDynamicArray;const aName:string);
       procedure JointBlock(var aInput:TPasLLMFloatDynamicArray;const aRoPE,aModulation:TPasLLMFloatDynamicArray;const aName:string);
      public
       // Both Base and SFT load their Diffusers transformer directory. The caller owns aLayers.
       constructor Create(const aDirectory:string;const aLayers:TPasLLMCondLayers);
       destructor Destroy; override;
       function Predict(const aImage:TPasLLMFloatDynamicArray;const aText:TPasLLMMOSSCondition;const aGridWidth,aGridHeight:TPasLLMInt32;
                        const aTimestep:TPasLLMFloat;const aSkipLayer:TPasLLMInt32=-1):TPasLLMFloatDynamicArray;
       function Denoise(const aNoise:TPasLLMFloatDynamicArray;const aPositive,aNegative:TPasLLMMOSSCondition;
                        const aGridWidth,aGridHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat=3.0;const aShift:TPasLLMFloat=5.0;
                        const aNegativeSkip:TPasLLMInt32=22;const aProgress:TPasLLMImageProgress=nil):TPasLLMFloatDynamicArray;
     end;

function MOSSImageSigmas(const aSteps:TPasLLMInt32;const aShift:TPasLLMFloat):TPasLLMFloatDynamicArray;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Tensor,PasLLM.Arch.HeartMuLa.Transformer;

const HeadWidth=128;
      TrainingSteps=1000;

function Quoted(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 if trim(aText)='' then begin
  raise EArgumentException.Create('A MOSS-Image layout field contains empty text');
 end;
 result:=TPasLLMSafeTensors.QuoteJSONString(aText);
end;

function Strings(const aName:TPasLLMUTF8String;const aValues:TPasLLMUTF8StringDynamicArray):TPasLLMUTF8String;
var Entry:TPasLLMSizeInt;
begin

 result:='';
 if length(aValues)>0 then begin
  result:=',"'+aName+'":[';
  for Entry:=0 to length(aValues)-1 do begin
   if Entry>0 then begin
    result:=result+',';
   end;
   result:=result+Quoted(aValues[Entry]);
  end;
  result:=result+']';
 end;

end;

function TPasLLMMOSSLayout.Prompt:TPasLLMUTF8String;
const Labels:array[TPasLLMMOSSItemKind] of TPasLLMUTF8String=('object','character','text');
      Canvases:array[TPasLLMMOSSCanvas] of TPasLLMUTF8String=('','single','multi_panel','collage');
var Index:TPasLLMSizeInt;
    Item:TPasLLMMOSSLayoutItem;
    X1,Y1,X2,Y2:TPasLLMInt32;

 function PixelEdge(const aValue:TPasLLMDouble;const aUpper:boolean):TPasLLMInt32;
 const HalfUnit:TPasLLMDouble=0.0000000005;
 var Fraction:TPasLLMDouble;
 begin

  // Only fractions within half a decimal nanounit can change floor or ceiling.
  // HalfUnit is the nearest double above the decimal midpoint.
  result:=trunc(aValue);
  Fraction:=aValue-result;
  if ((1.0-Fraction)<HalfUnit) or (aUpper and (Fraction>=HalfUnit)) then begin
   inc(result);
  end;

 end;

begin

 if (Width<=0) or (Height<=0) or ((Width mod 16)<>0) or ((Height mod 16)<>0) or (length(Items)=0) then begin
  raise EArgumentException.Create('MOSS-Image layout requires a 16-pixel canvas grid and at least one item');
 end;
 result:='{"summary":{"caption":'+Quoted(Caption)+Strings('meta',Meta);
 if Canvas<>TPasLLMMOSSCanvas.Unspecified then begin
  result:=result+',"canvas":'+Quoted(Canvases[Canvas]);
 end;
 result:=result+Strings('palette',Palette)+'},"items":[';

 for Index:=0 to length(Items)-1 do begin

  Item:=Items[Index];
  if IsNan(Item.Left) or IsNan(Item.Right) or IsNan(Item.Top) or IsNan(Item.Bottom) or
     (Item.Left<0) or (Item.Right>Width) or (Item.Left>=Item.Right) or
     (Item.Top<0) or (Item.Bottom>Height) or (Item.Top>=Item.Bottom) then begin
   raise EArgumentException.Create('MOSS-Image layout box exceeds its canvas or has no area');
  end;

  // Enclose fractional edges in pixels, then use centralized yxyx as the model was trained.
  X1:=PixelEdge(Item.Left,false)-(Width div 2);
  X2:=PixelEdge(Item.Right,true)-(Width div 2);
  Y1:=PixelEdge(Item.Top,false)-(Height div 2);
  Y2:=PixelEdge(Item.Bottom,true)-(Height div 2);
  if (X1>=X2) or (Y1>=Y2) then begin
   raise EArgumentException.Create('MOSS-Image layout box has no area at export precision');
  end;
  if Index>0 then begin
   result:=result+',';
  end;
  result:=result+'{"label":'+Quoted(Labels[Item.Kind])+',"caption":'+Quoted(Item.Caption);
  if (Item.Kind=TPasLLMMOSSItemKind.TextItem) or (Item.Text<>'') then begin
   result:=result+',"text":'+Quoted(Item.Text);
  end;
  result:=result+',"bbox":['+IntToStr(Y1)+','+IntToStr(X1)+','+IntToStr(Y2)+','+IntToStr(X2)+']'+
          Strings('tags',Item.Tags)+Strings('palette',Item.Palette)+'}';

 end;
 result:=result+'],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}';

end;

constructor TPasLLMMOSSImage.Create(const aDirectory:string;const aLayers:TPasLLMCondLayers);
var Path,FileName:string;
    Stream:TFileStream;
    Item:TPasJSONItem;
    Config:TPasJSONItemObject;

 function Dimension(const aName:string):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aName],0);
  if (Value<=0) or (Value>65536) then begin
   raise EReadError.Create('Invalid MOSS-Image dimension '+aName);
  end;
  result:=Value;
 end;

begin

 inherited Create;

 if not assigned(aLayers) then begin
  raise EArgumentException.Create('MOSS-Image requires execution layers');
 end;
 fOps:=aLayers;
 Path:=IncludeTrailingPathDelimiter(aDirectory);
 Stream:=TFileStream.Create(Path+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Item as TPasJSONItemObject;
   if TPasJSON.GetString(Config.Properties['_class_name'])<>'MOSSImageTransformer' then begin
    raise EReadError.Create('Expected a MOSSImageTransformer');
   end;
   fWidth:=Dimension('dim');
   fFeed:=Dimension('ffn_dim');
   fDepth:=Dimension('num_layers');
   fText:=Dimension('text_dim');
   fChannels:=Dimension('latent_channels');
   fFreq:=Dimension('freq_dim');
   fBase:=TPasJSON.GetNumber(Config.Properties['rope_base']);
   if (fWidth<>Dimension('num_heads')*HeadWidth) or odd(fFreq) or (fBase<=0) then begin
    raise EReadError.Create('Invalid MOSS-Image rotary dimensions');
   end;
  finally
   FreeAndNil(Item);
  end;
 finally
  FreeAndNil(Stream);
 end;

 FileName:=Path+'diffusion_pytorch_model.safetensors';
 if not FileExists(FileName) then begin
  FileName:=FileName+'.index.json';
 end;
 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(FileName);
 if fOps.DeviceMemoryBytes>0 then begin
  fWeights.MapReadOnly;
 end;

end;

destructor TPasLLMMOSSImage.Destroy;
begin

 // The cache keys refer to the checkpoint mapping until its last projection is released.
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 FreeAndNil(fWeights);
 inherited Destroy;

end;

function TPasLLMMOSSImage.Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
var Matrix:TPasLLMSafeTensorsTensor;
    Bias,Tile:TPasLLMFloatDynamicArray;
    Mapped:pointer;
    Offset,Count,Row,Column,TileRows:TPasLLMInt32;
    Target:TPasLLMSizeInt;

 function ProjectTile:TPasLLMFloatDynamicArray;
 var Weights:TPasLLMTensor;
     Start:TPasLLMInt64;
     Address:pointer;
 begin

  Start:=TPasLLMInt64(Offset)*aWidth;
  if assigned(Mapped) then begin

   Address:=pointer(TPasLLMPtrUInt(Mapped)+(TPasLLMPtrUInt(Start)*SizeOf(TPasLLMUInt16)));
   Weights:=TPasLLMTensor.Create(Address,TPasLLMTensorDataType.BF16,[CondCount(Count,aWidth)]);
   try
    fOps.BeginLayer;
    try
     result:=fOps.Read(fOps.ProjectPacked(fOps.Load(aInput,aWidth),Weights,self));
    finally
     fOps.EndLayer;
    end;
   finally
    Weights.Free;
   end;

  end else begin
   result:=HeartProject(fOps,aInput,Matrix.ReadAsFloats(Start,TPasLLMInt64(Count)*aWidth),aWidth);
  end;

 end;

begin

 result:=nil;
 Bias:=nil;
 Matrix:=HeartWeight(fWeights,aName+'.weight',[aOutputs,aWidth]);
 if not (Matrix.DataType in [TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.F32]) then begin
  raise EReadError.Create('Unsupported MOSS-Image weight type for '+aName);
 end;
 if aBias then begin
  Bias:=HeartWeight(fWeights,aName+'.bias',[aOutputs]).ReadAsFloats;
 end;

 // Cache BF16 weight tiles by their stable file addresses across diffusion steps.
 Mapped:=nil;
 if (Matrix.DataType=TPasLLMSafeTensorsDataType.BF16) and (not odd(aWidth)) and
    (Matrix.DataSize=TPasLLMInt64(aOutputs)*aWidth*SizeOf(TPasLLMUInt16)) then begin
  Mapped:=Matrix.MappedData;
 end;
 if assigned(Mapped) then begin
  TileRows:=max(1,(64*1024*1024) div (aWidth*SizeOf(TPasLLMUInt16)));
 end else begin
  // Keep the expanded host matrix within 16 MiB when a dense projection is necessary.
  TileRows:=max(1,(16*1024*1024) div (aWidth*SizeOf(TPasLLMFloat)));
 end;

 SetLength(result,CondCount(length(aInput) div aWidth,aOutputs));
 Offset:=0;
 while Offset<aOutputs do begin

  Count:=min(aOutputs-Offset,TileRows);
  Tile:=ProjectTile;
  for Row:=0 to (length(aInput) div aWidth)-1 do begin
   Target:=(TPasLLMSizeInt(Row)*aOutputs)+Offset;
   Move(Tile[TPasLLMSizeInt(Row)*Count],result[Target],Count*SizeOf(TPasLLMFloat));
   if aBias then begin
    for Column:=0 to Count-1 do begin
     result[Target+Column]:=result[Target+Column]+Bias[Offset+Column];
    end;
   end;
  end;
  inc(Offset,Count);

 end;

end;

function TPasLLMMOSSImage.Norm(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Tensor,Scale:TPasLLMCondTensor;
begin
 fOps.BeginLayer;
 try
  Tensor:=fOps.Load(aInput,aWidth);
  Scale:=fOps.Load(HeartWeight(fWeights,aName+'.weight',[aWidth]).ReadAsFloats,aWidth);
  result:=fOps.Read(fOps.Norm(Tensor,Scale));
 finally
  fOps.EndLayer;
 end;
end;

function TPasLLMMOSSImage.Angles(const aGridWidth,aGridHeight,aText:TPasLLMInt32):TPasLLMFloatDynamicArray;
const Bands=HeadWidth div 8;
var Images,Row,Axis,Band:TPasLLMInt32;
    Base:TPasLLMSizeInt;
    Positions:array[0..3] of TPasLLMFloat;
    Frequencies:array[0..Bands-1] of TPasLLMFloat;
    Angle:TPasLLMFloat;
begin

 result:=nil;
 Images:=CondCount(aGridHeight,aGridWidth);
 SetLength(result,CondCount(Images+aText,HeadWidth));
 for Band:=0 to Bands-1 do begin
  Frequencies[Band]:=power(fBase,-Band/Bands);
 end;

 for Row:=0 to Images+aText-1 do begin

  Positions[0]:=0;
  if Row<Images then begin
   Positions[1]:=aText;
   Positions[2]:=(Row div aGridWidth)-((aGridHeight-1)*0.5);
   Positions[3]:=(Row mod aGridWidth)-((aGridWidth-1)*0.5);
  end else begin
   Positions[1]:=Row-Images;
   Positions[2]:=0;
   Positions[3]:=0;
  end;

  for Axis:=0 to 3 do begin
   for Band:=0 to Bands-1 do begin
    Angle:=Positions[Axis]*Frequencies[Band];
    Base:=(TPasLLMSizeInt(Row)*HeadWidth)+(2*((Axis*Bands)+Band));
    result[Base]:=sin(Angle);
    result[Base+1]:=cos(Angle);
   end;
  end;

 end;

end;

function TPasLLMMOSSImage.Attention(const aName:string;const aQ,aK,aV,aRoPE:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Table,Q,K,V,Scale:TPasLLMCondTensor;
begin

 fOps.BeginLayer;
 try
  Table:=fOps.Load(aRoPE,HeadWidth);
  Q:=fOps.Load(aQ,fWidth);
  K:=fOps.Load(aK,fWidth);
  V:=fOps.Load(aV,fWidth);

  Scale:=fOps.Load(HeartWeight(fWeights,aName+'.q_norm.weight',[HeadWidth]).ReadAsFloats,HeadWidth);
  Q:=fOps.Rotate(fOps.Norm(Q,Scale),Table);
  Scale:=fOps.Load(HeartWeight(fWeights,aName+'.k_norm.weight',[HeadWidth]).ReadAsFloats,HeadWidth);
  K:=fOps.Rotate(fOps.Norm(K,Scale),Table);
  result:=fOps.Read(fOps.Attend(Q,K,V,nil,false,0));
 finally
  fOps.EndLayer;
 end;

end;

// Extract one part of a concatenated row-major projection.
function Slice(const aInput:TPasLLMFloatDynamicArray;const aWidth,aParts,aPart:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
begin

 result:=nil;
 SetLength(result,length(aInput) div aParts);
 for Row:=0 to (length(result) div aWidth)-1 do begin
  Offset:=((TPasLLMSizeInt(Row)*aParts)+aPart)*aWidth;
  Move(aInput[Offset],result[TPasLLMSizeInt(Row)*aWidth],aWidth*SizeOf(TPasLLMFloat));
 end;

end;

// SiTU bounds the hidden values and gates separately before multiplication.
procedure Gate(var aHidden:TPasLLMFloatDynamicArray;const aGate:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
    G,H,S:TPasLLMFloat;
begin

 for Index:=0 to length(aHidden)-1 do begin
  G:=aGate[Index];
  H:=aHidden[Index];
  if G<0 then begin
   S:=exp(G);
   S:=S/(1.0+S);
  end else begin
   S:=1.0/(1.0+exp(-G));
  end;
  aHidden[Index]:=4.0*tanh(G/4.0)*S*25.0*tanh(H/25.0);
 end;

end;

procedure AddResidual(var aTarget:TPasLLMFloatDynamicArray;const aValues,aModulation:TPasLLMFloatDynamicArray;const aWidth,aGate:TPasLLMInt32);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to length(aTarget)-1 do begin
  if length(aModulation)=0 then begin
   aTarget[Index]:=aTarget[Index]+aValues[Index];
  end else begin
   aTarget[Index]:=aTarget[Index]+(aValues[Index]*aModulation[(aGate*aWidth)+(Index mod aWidth)]);
  end;
 end;
end;

procedure Modulate(var aInput:TPasLLMFloatDynamicArray;const aParameters:TPasLLMFloatDynamicArray;const aWidth,aShift:TPasLLMInt32);
var Index:TPasLLMSizeInt;
    Param:TPasLLMInt32;
begin
 for Index:=0 to length(aInput)-1 do begin
  Param:=(aShift*aWidth)+(Index mod aWidth);
  aInput[Index]:=(aInput[Index]*(1+aParameters[Param+aWidth]))+aParameters[Param];
 end;
end;

procedure TPasLLMMOSSImage.RefineText(var aInput:TPasLLMFloatDynamicArray;const aRoPE:TPasLLMFloatDynamicArray;const aName:string);
var QKV,Hidden,Attended,Up,Weights:TPasLLMFloatDynamicArray;
begin

 Hidden:=Norm(aName+'.norm1',aInput,fWidth);
 QKV:=Project(aName+'.qkv',Hidden,fWidth,3*fWidth,true);
 Attended:=Attention(aName,Slice(QKV,fWidth,3,0),Slice(QKV,fWidth,3,1),Slice(QKV,fWidth,3,2),aRoPE);
 AddResidual(aInput,Project(aName+'.proj',Attended,fWidth,fWidth,true),nil,fWidth,0);

 Hidden:=Norm(aName+'.norm2',aInput,fWidth);
 Up:=Project(aName+'.ffn_up',Hidden,fWidth,fFeed,true);
 Weights:=Project(aName+'.ffn_gate',Hidden,fWidth,fFeed,true);
 Gate(Up,Weights);
 AddResidual(aInput,Project(aName+'.ffn_down',Up,fFeed,fWidth,true),nil,fWidth,0);

end;

procedure TPasLLMMOSSImage.JointBlock(var aInput:TPasLLMFloatDynamicArray;const aRoPE,aModulation:TPasLLMFloatDynamicArray;const aName:string);
var Hidden,Q,K,V,Up,Weights:TPasLLMFloatDynamicArray;
begin

 Hidden:=Norm(aName+'.norm1',aInput,fWidth);
 Modulate(Hidden,aModulation,fWidth,0);
 Q:=Project(aName+'.proj.q',Hidden,fWidth,fWidth,false);
 K:=Project(aName+'.proj.k',Hidden,fWidth,fWidth,false);
 V:=Project(aName+'.proj.v',Hidden,fWidth,fWidth,false);
 Hidden:=Attention(aName,Q,K,V,aRoPE);
 AddResidual(aInput,Project(aName+'.proj.o',Hidden,fWidth,fWidth,false),aModulation,fWidth,2);

 Hidden:=Norm(aName+'.norm2',aInput,fWidth);
 Modulate(Hidden,aModulation,fWidth,3);
 Hidden:=Project(aName+'.proj.ffn_up_gate',Hidden,fWidth,2*fFeed,false);
 Up:=Slice(Hidden,fFeed,2,0);
 Weights:=Slice(Hidden,fFeed,2,1);
 Gate(Up,Weights);
 AddResidual(aInput,Project(aName+'.proj.ffn_down',Up,fFeed,fWidth,false),aModulation,fWidth,5);

end;

function TPasLLMMOSSImage.Predict(const aImage:TPasLLMFloatDynamicArray;const aText:TPasLLMMOSSCondition;const aGridWidth,aGridHeight:TPasLLMInt32;
                                  const aTimestep:TPasLLMFloat;const aSkipLayer:TPasLLMInt32):TPasLLMFloatDynamicArray;
var ImageRows,TextRows,Valid,Row,Block,Index:TPasLLMInt32;
    Embedding,Time,Modulation,Head,RoPE,TextRoPE,Text,Joint:TPasLLMFloatDynamicArray;
    Angle:TPasLLMDouble;
begin

 if (length(aImage)<>PasLLMImageValueCount(aGridWidth,aGridHeight,fChannels,SizeOf(TPasLLMFloat))) or
    ((length(aImage) div fChannels)>(High(TPasLLMInt32) div fWidth)) or ((length(aText.Values) mod fText)<>0) or
    ((length(aText.Values) div fText)>4096) or (aSkipLayer< -1) or (aSkipLayer>=fDepth) or
    IsNan(aTimestep) or IsInfinite(aTimestep) then begin
  raise EArgumentException.Create('Invalid MOSS-Image input dimensions, skipped block or timestep');
 end;
 ImageRows:=length(aImage) div fChannels;
 TextRows:=length(aText.Values) div fText;
 if (length(aText.Mask)>0) and (length(aText.Mask)<>TextRows) then begin
  raise EArgumentException.Create('Invalid MOSS-Image prompt mask length');
 end;

 // Remove masked text rows before either text refinement or joint attention.
 SetLength(Text,length(aText.Values));
 Valid:=0;
 for Row:=0 to TextRows-1 do begin
  if length(aText.Mask)>0 then begin
   if aText.Mask[Row]=0 then begin
    continue;
   end;
   if aText.Mask[Row]<>1 then begin
    raise EArgumentException.Create('MOSS-Image prompt mask must be binary');
   end;
  end;
  Move(aText.Values[TPasLLMSizeInt(Row)*fText],Text[TPasLLMSizeInt(Valid)*fText],fText*SizeOf(TPasLLMFloat));
  inc(Valid);
 end;
 if (Valid=0) or (ImageRows>High(TPasLLMInt32)-Valid) then begin
  raise EArgumentException.Create('Invalid MOSS-Image joint sequence length');
 end;
 SetLength(Text,CondCount(Valid,fText));

 SetLength(Embedding,fFreq);
 for Index:=0 to (fFreq div 2)-1 do begin
  Angle:=aTimestep*power(10000.0,-Index/(fFreq div 2));
  Embedding[Index]:=cos(Angle);
  Embedding[(fFreq div 2)+Index]:=sin(Angle);
 end;
 Time:=Project('time_embedding.0',Embedding,fFreq,fWidth,true);
 for Index:=0 to fWidth-1 do begin
  Time[Index]:=Time[Index]*(0.5+0.5*tanh(0.5*Time[Index]));
 end;
 Time:=Project('time_embedding.2',Time,fWidth,fWidth,true);
 Modulation:=Project('shared_block_modulation',Time,fWidth,fWidth*6,true);
 Head:=Project('video_head_modulation',Time,fWidth,fWidth*2,true);

 RoPE:=Angles(aGridWidth,aGridHeight,Valid);
 TextRoPE:=copy(RoPE,TPasLLMSizeInt(ImageRows)*HeadWidth,TPasLLMSizeInt(Valid)*HeadWidth);
 Text:=Project('text_embedder.proj',Text,fText,fWidth,true);
 for Block:=0 to 1 do begin
  RefineText(Text,TextRoPE,'text_embedder.blocks.'+IntToStr(Block));
 end;

 Joint:=Project('video_embedder',aImage,fChannels,fWidth,true);
 SetLength(Joint,CondCount(ImageRows+Valid,fWidth));
 Move(Text[0],Joint[TPasLLMSizeInt(ImageRows)*fWidth],length(Text)*SizeOf(TPasLLMFloat));
 for Block:=0 to fDepth-1 do begin
  if Block<>aSkipLayer then begin
   JointBlock(Joint,RoPE,Modulation,'layers.'+IntToStr(Block));
  end;
 end;

 SetLength(Joint,CondCount(ImageRows,fWidth));
 Joint:=Norm('final_norm_video',Joint,fWidth);
 Modulate(Joint,Head,fWidth,0);
 result:=Project('final_linear_video',Joint,fWidth,fChannels,false);

end;

function MOSSImageSigmas(const aSteps:TPasLLMInt32;const aShift:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Step,Count,Nearest,Lower:TPasLLMInt32;
    Endpoint,Position,Sigma,Scaled:TPasLLMFloat;
begin

 result:=nil;
 if (aSteps<1) or (aShift<=0) or IsNan(aShift) or IsInfinite(aShift) then begin
  raise EArgumentException.Create('Invalid MOSS-Image schedule');
 end;
 SetLength(result,min(TrainingSteps,aSteps)+1);
 Endpoint:=aShift/(TrainingSteps+aShift-1);
 Count:=0;

 // Snap each shifted sigma to the nearest point of the original 1000-step training grid.
 for Step:=0 to aSteps-1 do begin
  Position:=1.0;
  if aSteps>1 then begin
   Position:=1.0-(1.0-Endpoint)*(Step/(aSteps-1));
  end;
  Sigma:=aShift*Position/(1.0+((aShift-1.0)*Position));
  Scaled:=Sigma*TrainingSteps;
  Lower:=floor(Scaled);
  Nearest:=min(TrainingSteps,max(1,Lower+ord(Scaled-Lower>0.5)));
  Sigma:=Nearest/TrainingSteps;
  if (Count=0) or (Sigma<>result[Count-1]) then begin
   result[Count]:=Sigma;
   inc(Count);
  end;
 end;
 result[Count]:=0.0;
 SetLength(result,Count+1);

end;

function TPasLLMMOSSImage.Denoise(const aNoise:TPasLLMFloatDynamicArray;const aPositive,aNegative:TPasLLMMOSSCondition;
                                  const aGridWidth,aGridHeight,aSteps:TPasLLMInt32;const aGuidance,aShift:TPasLLMFloat;
                                  const aNegativeSkip:TPasLLMInt32;const aProgress:TPasLLMImageProgress):TPasLLMFloatDynamicArray;
var Sigmas,Velocity,Unconditional:TPasLLMFloatDynamicArray;
    Step,Count:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Timestep,Delta:TPasLLMFloat;
begin

 if (aGuidance<0) or IsNan(aGuidance) or IsInfinite(aGuidance) then begin
  raise EArgumentException.Create('Invalid MOSS-Image guidance scale');
 end;
 Sigmas:=MOSSImageSigmas(aSteps,aShift);
 Count:=length(Sigmas)-1;
 result:=copy(aNoise);
 PasLLMImageReport(aProgress,TPasLLMImageStage.Denoiser,0,Count);

 for Step:=0 to Count-1 do begin

  Timestep:=Sigmas[Step]*TrainingSteps;
  Delta:=Sigmas[Step+1]-Sigmas[Step];
  Velocity:=Predict(result,aPositive,aGridWidth,aGridHeight,Timestep);
  if aGuidance<>1.0 then begin
   Unconditional:=Predict(result,aNegative,aGridWidth,aGridHeight,Timestep,aNegativeSkip);
   for Index:=0 to length(Velocity)-1 do begin
    Velocity[Index]:=Unconditional[Index]+(aGuidance*(Velocity[Index]-Unconditional[Index]));
   end;
  end;

  for Index:=0 to length(result)-1 do begin
   result[Index]:=result[Index]+(Delta*Velocity[Index]);
  end;
  PasLLMImageReport(aProgress,TPasLLMImageStage.Denoiser,Step+1,Count);

 end;

end;

end.
