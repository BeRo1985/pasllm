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
unit PasLLM.Arch.Flux3Image;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Image,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers;

type // One sample, row-major. Each token has four floating-point RoPE coordinates.
     TPasLLMFlux3Tokens=record
      Values,IDs:TPasLLMFloatDynamicArray;
     end;

     { TPasLLMFlux3DiT }
     TPasLLMFlux3DiT=class
      private
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fLayers:TPasLLMCondLayers;
       fHidden,fImageWidth,fTextWidth,fModeDepth,fSingleDepth:TPasLLMInt32;
       fFlowMap:boolean;
       function Weight(const aName:string;const aRank:TPasLLMInt32):TPasLLMSafeTensorsTensor;
       function Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aInputWidth,aOutputWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function EmbedTime(const aName:string;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
       procedure NormalizeHeads(var aInput:TPasLLMFloatDynamicArray;const aName:string;const aIDs:TPasLLMFloatDynamicArray);
       procedure Block(var aHidden:TPasLLMFloatDynamicArray;const aIDs,aModulation:TPasLLMFloatDynamicArray;const aName:string);
      public
       // The caller owns the CPU or GPU layers and keeps them alive through all predictions.
       constructor Create(const aPath:string;const aLayers:TPasLLMCondLayers;const aModeDepth:TPasLLMInt32=5;const aSingleDepth:TPasLLMInt32=28);
       destructor Destroy; override;
       function Velocity(const aImage,aReference,aText:TPasLLMFlux3Tokens;const aTime:TPasLLMFloat;const aTargetTime:TPasLLMFloat=-1):TPasLLMFloatDynamicArray;
       function Denoise(const aNoise,aReference,aText,aEmptyPrompt:TPasLLMFlux3Tokens;const aSteps:TPasLLMInt32;
                        const aGuidance:TPasLLMFloat=4.0;const aAlpha:TPasLLMFloat=16.0;
                        const aProgress:TPasLLMImageProgress=nil):TPasLLMFloatDynamicArray;
       property FlowMap:boolean read fFlowMap;
     end;

function Flux3ImageIDs(const aRows,aColumns:TPasLLMInt32;const aReferenceIndex:TPasLLMInt32=-1):TPasLLMFloatDynamicArray;
function Flux3TextIDs(const aTokens:TPasLLMInt32):TPasLLMFloatDynamicArray;

implementation

uses Math,PasLLM.Tensor,PasLLM.Arch.Flux3Image.Quant;

const HeadWidth=128;
      AxisWidth=32;
      TimeHalf=128;

function Flux3ImageIDs(const aRows,aColumns,aReferenceIndex:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
begin

 result:=nil;
 if (aReferenceIndex< -1) or (aReferenceIndex>=10) or (TPasLLMInt64(aRows)*aColumns>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 image grid or reference index');
 end;

 SetLength(result,CondCount(CondCount(aRows,aColumns),4));
 for Row:=0 to aRows-1 do begin
  for Column:=0 to aColumns-1 do begin
   Offset:=((TPasLLMSizeInt(Row)*aColumns)+Column)*4;
   result[Offset+1]:=Row*0.5;
   result[Offset+2]:=Column*0.5;
   result[Offset+3]:=-(1+aReferenceIndex);
  end;
 end;

end;

function Flux3TextIDs(const aTokens:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index:TPasLLMInt32;
begin

 result:=nil;
 SetLength(result,CondCount(aTokens,4));
 for Index:=0 to aTokens-1 do begin
  result[(TPasLLMSizeInt(Index)*4)+3]:=Index;
 end;

end;

function SiLU(const aValue:TPasLLMFloat):TPasLLMFloat;
var Factor:TPasLLMFloat;
begin
 if aValue>=0.0 then begin
  result:=aValue/(1.0+exp(-aValue));
 end else begin
  Factor:=exp(aValue);
  result:=(aValue*Factor)/(1.0+Factor);
 end;
end;

procedure Activate(var aData:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to length(aData)-1 do begin
  aData[Index]:=SiLU(aData[Index]);
 end;
end;

{ TPasLLMFlux3DiT }

constructor TPasLLMFlux3DiT.Create(const aPath:string;const aLayers:TPasLLMCondLayers;const aModeDepth,aSingleDepth:TPasLLMInt32);
var Matrix:TPasLLMSafeTensorsTensor;
begin

 inherited Create;

 if (not assigned(aLayers)) or (aModeDepth<1) or (aSingleDepth<1) then begin
  raise EArgumentException.Create('FLUX 3 requires layers and positive block counts');
 end;

 fLayers:=aLayers;
 fModeDepth:=aModeDepth;
 fSingleDepth:=aSingleDepth;
 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(aPath);
 if fLayers.DeviceMemoryBytes>0 then begin
  fWeights.MapReadOnly;
 end;

 // The target-time embedder distinguishes the distilled flow map.
 fFlowMap:=assigned(fWeights.Find('ref_time_in.in_layer.weight'));
 Matrix:=Weight('emb_in.image.weight',2);
 if (Matrix.Shape[0]<=0) or (Matrix.Shape[0]>(High(TPasLLMInt32) div 6)) or
    ((Matrix.Shape[0] mod HeadWidth)<>0) or (Matrix.Shape[1]<=0) or (Matrix.Shape[1]>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 image projection');
 end;
 fHidden:=Matrix.Shape[0];
 fImageWidth:=Flux3ProjectionWidth(Matrix);

 Matrix:=Weight('txt_in.weight',2);
 if (Matrix.Shape[0]<>fHidden) or (Matrix.Shape[1]<=0) or (Matrix.Shape[1]>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 text projection');
 end;
 fTextWidth:=Flux3ProjectionWidth(Matrix);

end;

destructor TPasLLMFlux3DiT.Destroy;
begin

 if assigned(fLayers) then begin
  fLayers.ReleasePacked(self);
 end;

 FreeAndNil(fWeights);
 inherited Destroy;

end;

function TPasLLMFlux3DiT.Weight(const aName:string;const aRank:TPasLLMInt32):TPasLLMSafeTensorsTensor;
begin

 result:=fWeights.Find(aName);
 if (not assigned(result)) or (length(result.Shape)<>aRank) then begin
  raise EArgumentException.Create('Missing or invalid FLUX 3 tensor '+aName);
 end;

 if (not (result.DataType in [TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.F32])) and
    ((aRank<>2) or (not (result.DataType in [TPasLLMSafeTensorsDataType.F8_E4M3,TPasLLMSafeTensorsDataType.U8]))) then begin
  raise EArgumentException.Create('Unsupported FLUX 3 weight type for '+aName);
 end;

end;

function TPasLLMFlux3DiT.Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aInputWidth,aOutputWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
const TileElements=4*1024*1024;
var Matrix:TPasLLMSafeTensorsTensor;
    Rows,First,Count,TileRows,Row:TPasLLMInt32;
    Mapped,Address:pointer;
    PackedWeights:TPasLLMTensor;
    Start:TPasLLMInt64;
    InputTensor,WeightTensor:TPasLLMCondTensor;
    Tile:TPasLLMFloatDynamicArray;
begin

 result:=nil;
 Matrix:=Weight(aName+'.weight',2);
 if (Matrix.Shape[0]<>aOutputWidth) or (Flux3ProjectionWidth(Matrix)<>aInputWidth) or
    ((length(aInput) mod aInputWidth)<>0) or ((length(aInput) div aInputWidth)>(High(TPasLLMInt32) div aOutputWidth)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 projection dimensions for '+aName);
 end;
 if Matrix.DataType in [TPasLLMSafeTensorsDataType.F8_E4M3,TPasLLMSafeTensorsDataType.U8] then begin
  result:=Flux3QuantizedProject(fLayers,fWeights,aName,Matrix,aInput,aInputWidth,aOutputWidth);
  exit;
 end;

 Rows:=length(aInput) div aInputWidth;

 // Expanded host tiles remain bounded when the checkpoint or device cannot supply packed weights.
 Mapped:=nil;
 if (Matrix.DataType=TPasLLMSafeTensorsDataType.BF16) and (not odd(aInputWidth)) and
    (Matrix.DataSize=TPasLLMInt64(aOutputWidth)*aInputWidth*SizeOf(TPasLLMUInt16)) then begin
  Mapped:=Matrix.MappedData;
 end;

 if assigned(Mapped) then begin
  TileRows:=max(1,(32*1024*1024) div aInputWidth);
 end else begin
  TileRows:=max(1,TileElements div aInputWidth);
 end;
 First:=0;

 // Materialize a bounded range of output channels, including for the 20480-wide text projection.
 while First<aOutputWidth do begin

  Count:=min(TileRows,aOutputWidth-First);
  Start:=TPasLLMInt64(First)*aInputWidth;
  fLayers.BeginLayer;
  try
   InputTensor:=fLayers.Load(aInput,aInputWidth);
   if assigned(Mapped) then begin

    // Keep the original BF16 weight tile resident across repeated Euler predictions.
    Address:=pointer(TPasLLMPtrUInt(Mapped)+(TPasLLMPtrUInt(Start)*SizeOf(TPasLLMUInt16)));
    PackedWeights:=TPasLLMTensor.Create(Address,TPasLLMTensorDataType.BF16,[CondCount(Count,aInputWidth)]);
    try
     Tile:=fLayers.Read(fLayers.ProjectPacked(InputTensor,PackedWeights,self));
    finally
     PackedWeights.Free;
    end;

   end else begin
    WeightTensor:=fLayers.Load(Matrix.ReadAsFloats(Start,TPasLLMInt64(Count)*aInputWidth),aInputWidth);
    Tile:=fLayers.Read(fLayers.Project(InputTensor,WeightTensor));
   end;
  finally
   fLayers.EndLayer;
  end;

  if Count=aOutputWidth then begin
   result:=Tile;
   exit;
  end;

  if First=0 then begin
   SetLength(result,CondCount(Rows,aOutputWidth));
  end;
  for Row:=0 to Rows-1 do begin
   Move(Tile[TPasLLMSizeInt(Row)*Count],result[(TPasLLMSizeInt(Row)*aOutputWidth)+First],Count*SizeOf(TPasLLMFloat));
  end;
  inc(First,Count);

 end;

end;

function TPasLLMFlux3DiT.EmbedTime(const aName:string;const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Index:TPasLLMInt32;
    Angle:TPasLLMFloat;
    Embedding:TPasLLMFloatDynamicArray;
begin

 SetLength(Embedding,TimeHalf*2);
 for Index:=0 to TimeHalf-1 do begin
  Angle:=1000.0*aTime*exp(-ln(10000.0)*Index/TimeHalf);
  Embedding[Index]:=cos(Angle);
  Embedding[TimeHalf+Index]:=sin(Angle);
 end;

 Embedding:=Project(aName+'.in_layer',Embedding,TimeHalf*2,fHidden);
 Activate(Embedding);
 result:=Project(aName+'.out_layer',Embedding,fHidden,fHidden);

end;

// Each head uses a learned RMS scale followed by independent rotations on four axes.
procedure TPasLLMFlux3DiT.NormalizeHeads(var aInput:TPasLLMFloatDynamicArray;const aName:string;const aIDs:TPasLLMFloatDynamicArray);
var Matrix:TPasLLMSafeTensorsTensor;
    Scale,Cosines,Sines:TPasLLMFloatDynamicArray;
    Row,Head,Channel,Pair:TPasLLMInt32;
    Base:TPasLLMSizeInt;
    Sum,Angle:TPasLLMDouble;
    Factor,X,Y:TPasLLMFloat;
begin

 Matrix:=Weight(aName+'.scale',1);
 if Matrix.Shape[0]<>HeadWidth then begin
  raise EArgumentException.Create('Invalid FLUX 3 head scale '+aName);
 end;
 Scale:=Matrix.ReadAsFloats;
 SetLength(Cosines,HeadWidth div 2);
 SetLength(Sines,HeadWidth div 2);

 for Row:=0 to (length(aIDs) div 4)-1 do begin

  for Pair:=0 to (HeadWidth div 2)-1 do begin
   Angle:=aIDs[(TPasLLMSizeInt(Row)*4)+((Pair*2) div AxisWidth)]*
          exp(-ln(10000.0)*((Pair*2) mod AxisWidth)/AxisWidth);
   Cosines[Pair]:=cos(Angle);
   Sines[Pair]:=sin(Angle);
  end;

  for Head:=0 to (fHidden div HeadWidth)-1 do begin

   Base:=(TPasLLMSizeInt(Row)*fHidden)+(Head*HeadWidth);
   Sum:=0.0;
   for Channel:=0 to HeadWidth-1 do begin
    Sum:=Sum+sqr(aInput[Base+Channel]);
   end;
   Factor:=1.0/sqrt((Sum/HeadWidth)+1e-6);

   for Pair:=0 to (HeadWidth div 2)-1 do begin
    Channel:=Pair*2;
    X:=aInput[Base+Channel]*Factor*Scale[Channel];
    Y:=aInput[Base+Channel+1]*Factor*Scale[Channel+1];
    aInput[Base+Channel]:=(X*Cosines[Pair])-(Y*Sines[Pair]);
    aInput[Base+Channel+1]:=(X*Sines[Pair])+(Y*Cosines[Pair]);
   end;

  end;

 end;

end;

// The caller supplies one modulation per row, or one shared by all rows of a modality.
function Modulated(const aData,aParameters:TPasLLMFloatDynamicArray;const aWidth,aChunks:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Column:TPasLLMInt32;
    Base,ParamBase:TPasLLMSizeInt;
    Mean,Variance:TPasLLMDouble;
    Factor:TPasLLMFloat;
begin

 result:=nil;
 SetLength(result,length(aData));
 for Row:=0 to (length(aData) div aWidth)-1 do begin

  Base:=TPasLLMSizeInt(Row)*aWidth;
  ParamBase:=(Base*aChunks) mod length(aParameters);
  Mean:=0.0;
  for Column:=0 to aWidth-1 do begin
   Mean:=Mean+aData[Base+Column];
  end;
  Mean:=Mean/aWidth;

  Variance:=0.0;
  for Column:=0 to aWidth-1 do begin
   Variance:=Variance+sqr(aData[Base+Column]-Mean);
  end;
  Factor:=1.0/sqrt((Variance/aWidth)+1e-6);

  for Column:=0 to aWidth-1 do begin
   result[Base+Column]:=((aData[Base+Column]-Mean)*Factor*(1.0+aParameters[ParamBase+aWidth+Column]))+aParameters[ParamBase+Column];
  end;

 end;

end;

procedure TPasLLMFlux3DiT.Block(var aHidden:TPasLLMFloatDynamicArray;const aIDs,aModulation:TPasLLMFloatDynamicArray;const aName:string);
var Input,Q,K,V,Attn,Feed,Gated:TPasLLMFloatDynamicArray;
    QueryTensor,KeyTensor,ValueTensor:TPasLLMCondTensor;
    Rows,Row,Column,FeedWidth:TPasLLMInt32;
    Base,ParamBase:TPasLLMSizeInt;
begin

 Rows:=length(aIDs) div 4;
 Input:=Modulated(aHidden,aModulation,fHidden,3);
 Q:=Project(aName+'.q_proj',Input,fHidden,fHidden);
 K:=Project(aName+'.k_proj',Input,fHidden,fHidden);
 V:=Project(aName+'.v_proj',Input,fHidden,fHidden);
 NormalizeHeads(Q,aName+'.norm.query_norm',aIDs);
 NormalizeHeads(K,aName+'.norm.key_norm',aIDs);

 // The image, reference and text all use unrestricted attention within the current stream.
 fLayers.BeginLayer;
 try
  QueryTensor:=fLayers.Load(Q,fHidden);
  KeyTensor:=fLayers.Load(K,fHidden);
  ValueTensor:=fLayers.Load(V,fHidden);
  Attn:=fLayers.Read(fLayers.Attend(QueryTensor,KeyTensor,ValueTensor,nil,false,0));
 finally
  fLayers.EndLayer;
 end;
 Q:=nil;
 K:=nil;
 V:=nil;
 Attn:=Project(aName+'.attn_out',Attn,fHidden,fHidden);

 // The parallel MLP reads the same modulated input as the attention branch.
 FeedWidth:=fHidden*3;
 Feed:=Project(aName+'.mlp_in',Input,fHidden,FeedWidth*2);
 SetLength(Gated,CondCount(Rows,FeedWidth));
 for Row:=0 to Rows-1 do begin
  Base:=TPasLLMSizeInt(Row)*FeedWidth;
  for Column:=0 to FeedWidth-1 do begin
   Gated[Base+Column]:=SiLU(Feed[(Base*2)+Column])*Feed[(Base*2)+FeedWidth+Column];
  end;
 end;
 Feed:=Project(aName+'.mlp_out',Gated,FeedWidth,fHidden);

 for Row:=0 to Rows-1 do begin
  Base:=TPasLLMSizeInt(Row)*fHidden;
  ParamBase:=((Base*3) mod length(aModulation))+(fHidden*2);
  for Column:=0 to fHidden-1 do begin
   aHidden[Base+Column]:=aHidden[Base+Column]+(aModulation[ParamBase+Column]*(Attn[Base+Column]+Feed[Base+Column]));
  end;
 end;

end;

function TPasLLMFlux3DiT.Velocity(const aImage,aReference,aText:TPasLLMFlux3Tokens;const aTime,aTargetTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
const ModeNames:array[0..2] of string=('image','image_cond','txt');
      InputNames:array[0..2] of string=('emb_in.image','emb_in.image_cond','txt_in');
      BlockNames:array[0..2] of string=('content_mode_blocks.image.','content_mode_blocks.image_cond.','txt_mode_blocks.');
type TModeValues=array[0..2] of TPasLLMFloatDynamicArray;
var Streams:array[0..2] of TPasLLMFlux3Tokens;
    Widths,Rows:array[0..2] of TPasLLMInt32;
    Hidden,SingleMod:TModeValues;
    ImageTime,CleanTime,RefTime,Time,EarlyMod,AllHidden,AllIDs,AllMod:TPasLLMFloatDynamicArray;
    Mode,Depth,Total,Row,Position,Index:TPasLLMInt32;
    ModWidth:TPasLLMSizeInt;
begin

 if IsNan(aTime) or (aTime<0.0) or (aTime>1.0) or IsNan(aTargetTime) or
    (fFlowMap and ((aTargetTime<0) or (aTargetTime>aTime))) or ((not fFlowMap) and (aTargetTime<>-1)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 timestep for this checkpoint');
 end;

 Streams[0]:=aImage;
 Streams[1]:=aReference;
 Streams[2]:=aText;
 Hidden:=Default(TModeValues);
 SingleMod:=Default(TModeValues);
 Widths[0]:=fImageWidth;
 Widths[1]:=fImageWidth;
 Widths[2]:=fTextWidth;
 Total:=0;
 for Mode:=0 to 2 do begin
  if ((length(Streams[Mode].IDs) mod 4)<>0) or ((length(Streams[Mode].IDs) div 4)>High(TPasLLMInt32)-Total) then begin
   raise EArgumentException.Create('Invalid FLUX 3 coordinates for '+ModeNames[Mode]);
  end;
  Rows[Mode]:=length(Streams[Mode].IDs) div 4;
  if ((Mode<>1) and (Rows[Mode]=0)) or (length(Streams[Mode].Values)<>(TPasLLMInt64(Rows[Mode])*Widths[Mode])) then begin
   raise EArgumentException.Create('Invalid FLUX 3 input for '+ModeNames[Mode]);
  end;
  inc(Total,Rows[Mode]);
 end;

 ImageTime:=EmbedTime('time_in',aTime);
 CleanTime:=EmbedTime('time_in',0.0);
 if fFlowMap then begin
  RefTime:=EmbedTime('ref_time_in',aTargetTime);
  for Index:=0 to fHidden-1 do begin
   ImageTime[Index]:=ImageTime[Index]+RefTime[Index];
   CleanTime[Index]:=CleanTime[Index]+RefTime[Index];
  end;
 end;
 Activate(ImageTime);
 Activate(CleanTime);

 // Each modality has independent input, attention blocks and modulation weights.
 for Mode:=0 to 2 do begin

  if Rows[Mode]=0 then begin
   continue;
  end;
  if Mode=0 then begin
   Time:=ImageTime;
  end else begin
   Time:=CleanTime;
  end;

  EarlyMod:=Project('early_stream_modulations.'+ModeNames[Mode]+'.lin',Time,fHidden,3*fHidden);
  SingleMod[Mode]:=Project('single_stream_modulations.'+ModeNames[Mode]+'.lin',Time,fHidden,3*fHidden);
  Hidden[Mode]:=Project(InputNames[Mode],Streams[Mode].Values,Widths[Mode],fHidden);
  for Depth:=0 to fModeDepth-1 do begin
   Block(Hidden[Mode],Streams[Mode].IDs,EarlyMod,BlockNames[Mode]+IntToStr(Depth));
  end;

 end;

 // Merge image, optional reference image tokens and text for the joint blocks.
 ModWidth:=3*fHidden;
 SetLength(AllHidden,CondCount(Total,fHidden));
 SetLength(AllIDs,CondCount(Total,4));
 SetLength(AllMod,CondCount(Total,ModWidth));
 Position:=0;
 for Mode:=0 to 2 do begin

  if Rows[Mode]=0 then begin
   continue;
  end;
  Move(Hidden[Mode][0],AllHidden[TPasLLMSizeInt(Position)*fHidden],length(Hidden[Mode])*SizeOf(TPasLLMFloat));
  Move(Streams[Mode].IDs[0],AllIDs[TPasLLMSizeInt(Position)*4],length(Streams[Mode].IDs)*SizeOf(TPasLLMFloat));
  for Row:=0 to Rows[Mode]-1 do begin
   Move(SingleMod[Mode][0],AllMod[(Position+Row)*ModWidth],ModWidth*SizeOf(TPasLLMFloat));
  end;
  inc(Position,Rows[Mode]);
  Hidden[Mode]:=nil;

 end;

 for Depth:=0 to fSingleDepth-1 do begin
  Block(AllHidden,AllIDs,AllMod,'single_blocks.'+IntToStr(Depth));
 end;

 // Only the generated image rows contribute to velocity.
 SetLength(AllHidden,CondCount(Rows[0],fHidden));
 EarlyMod:=Project('final_layer.image.adaLN_modulation.1',ImageTime,fHidden,2*fHidden);
 result:=Project('final_layer.image.linear',Modulated(AllHidden,EarlyMod,fHidden,2),fHidden,fImageWidth);

end;

function TPasLLMFlux3DiT.Denoise(const aNoise,aReference,aText,aEmptyPrompt:TPasLLMFlux3Tokens;const aSteps:TPasLLMInt32;
                                 const aGuidance,aAlpha:TPasLLMFloat;const aProgress:TPasLLMImageProgress):TPasLLMFloatDynamicArray;
var Image:TPasLLMFlux3Tokens;
    Conditional,Unconditional:TPasLLMFloatDynamicArray;
    Step:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Current,Target,Fraction,Delta:TPasLLMFloat;
begin

 if (aSteps<1) or (aAlpha<=0) or IsNan(aAlpha) or IsInfinite(aAlpha) or IsNan(aGuidance) or IsInfinite(aGuidance) then begin
  raise EArgumentException.Create('Invalid FLUX 3 sampling settings');
 end;
 Image.IDs:=aNoise.IDs;
 Image.Values:=copy(aNoise.Values);
 Current:=1.0;

 PasLLMImageReport(aProgress,TPasLLMImageStage.Denoiser,0,aSteps);
 for Step:=1 to aSteps do begin

  Fraction:=(aSteps-Step)/aSteps;
  Target:=(aAlpha*Fraction)/(1.0+((aAlpha-1.0)*Fraction));
  Delta:=Target-Current;

  if fFlowMap then begin
   Conditional:=Velocity(Image,aReference,aText,Current,Target);
  end else begin
   Unconditional:=Velocity(Image,aReference,aEmptyPrompt,Current);
   Conditional:=Velocity(Image,aReference,aText,Current);
   for Index:=0 to length(Conditional)-1 do begin
    Conditional[Index]:=Unconditional[Index]+(aGuidance*(Conditional[Index]-Unconditional[Index]));
   end;
  end;

  for Index:=0 to length(Image.Values)-1 do begin
   Image.Values[Index]:=Image.Values[Index]+(Delta*Conditional[Index]);
  end;
  Current:=Target;
  PasLLMImageReport(aProgress,TPasLLMImageStage.Denoiser,Step,aSteps);

 end;
 result:=Image.Values;

end;

end.
