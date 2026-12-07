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
unit PasLLM.Arch.HeartCodec;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors;

type TPasLLMHeartCodecProgress=procedure(const aStep,aSteps:TPasLLMInt32) of object;

     TPasLLMHeartCodec=class
      private
       fBooks:array[0..7] of TPasLLMFloatDynamicArray;
       fProjectWeight:TPasLLMFloatDynamicArray;
       fProjectBias:TPasLLMFloatDynamicArray;
       fConditionWeight:TPasLLMFloatDynamicArray;
       fConditionBias:TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint);

       // Eight indices per 80 ms input frame, 512 floats per 40 ms output frame.
       function Condition(const aCodes:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
     end;

     // Shared scalar decoder for the 25 Hz stereo latents from flow matching.
     TPasLLMHeartWaveDecoder=class
      private
       type TPasLLMHeartConv=record
             Inputs:TPasLLMInt32;
             Outputs:TPasLLMInt32;
             Taps:TPasLLMInt32;
             Weight:TPasLLMFloatDynamicArray;
             Bias:TPasLLMFloatDynamicArray;
            end;
            TPasLLMHeartResidual=record
             First:TPasLLMHeartConv;
             Second:TPasLLMHeartConv;
             FirstSlope:TPasLLMFloat;
             SecondSlope:TPasLLMFloat;
            end;
            PPasLLMHeartResidual=^TPasLLMHeartResidual;
            TPasLLMHeartWaveStage=record
             Up:TPasLLMHeartConv;
             Blocks:array[0..4] of TPasLLMHeartResidual;
            end;
       var fFirst:TPasLLMHeartConv;
           fPost:TPasLLMHeartConv;
           fOutput:TPasLLMHeartConv;
           fPostSlope:TPasLLMFloat;
           fStages:array[0..4] of TPasLLMHeartWaveStage;
       function Convolve(const aConv:TPasLLMHeartConv;const aInput:TPasLLMFloatDynamicArray;
                         const aDilation,aPadding:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Upsample(const aConv:TPasLLMHeartConv;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint);
       // Input is frame-major [frames,2,128]. Output is planar stereo at 48 kHz.
       function Decode(const aLatents:TPasLLMFloatDynamicArray;const aProgress:TPasLLMHeartCodecProgress=nil;
                       const aWindow:TPasLLMInt32=0;const aWindows:TPasLLMInt32=1):TPasLLMFloatDynamicArray;
     end;

implementation

uses SysUtils,Classes,Math,PasLLM.Arch.HTDemucs.Matrix;

function HeartWeight(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aName:string;
                     const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
var Tensor:TPasLLMSafeTensorsTensor;
    Index:TPasLLMInt32;
begin

 Tensor:=aCheckpoint.Find(aName);
 if (not assigned(Tensor)) or (length(Tensor.Shape)<>length(aShape)) then begin
  raise EReadError.Create('Missing or incompatible HeartCodec tensor '+aName);
 end;

 for Index:=0 to high(aShape) do begin
  if Tensor.Shape[Index]<>aShape[Index] then begin
   raise EReadError.Create('Incompatible HeartCodec tensor '+aName);
  end;
 end;

 result:=Tensor.ReadAsFloats;

end;

constructor TPasLLMHeartCodec.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint);
var Book:TPasLLMInt32;
begin

 inherited Create;

 for Book:=0 to high(fBooks) do begin
  fBooks[Book]:=HeartWeight(aCheckpoint,'flow_matching.vq_embed.layers.'+IntToStr(Book)+'._codebook.embed',[1,8192,32]);
 end;

 fProjectWeight:=HeartWeight(aCheckpoint,'flow_matching.vq_embed.project_out.weight',[512,32]);
 fProjectBias:=HeartWeight(aCheckpoint,'flow_matching.vq_embed.project_out.bias',[512]);
 fConditionWeight:=HeartWeight(aCheckpoint,'flow_matching.cond_feature_emb.weight',[512,512]);
 fConditionBias:=HeartWeight(aCheckpoint,'flow_matching.cond_feature_emb.bias',[512]);

end;

function TPasLLMHeartCodec.Condition(const aCodes:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
var Frames,Frame,Book,Column,Code:TPasLLMSizeInt;
    Residual,Projected:TPasLLMFloatDynamicArray;
begin

 result:=nil;
 if (length(aCodes) mod length(fBooks))<>0 then begin
  raise EArgumentException.Create('HeartCodec needs eight indices per audio frame');
 end;

 Frames:=length(aCodes) div length(fBooks);
 if Frames=0 then begin
  exit;
 end;

 if Frames>High(TPasLLMSizeInt) div (1024*SizeOf(TPasLLMFloat)) then begin
  raise ERangeError.Create('HeartCodec condition exceeds address space');
 end;

 // Sum one residual embedding from each codebook in model order.
 SetLength(Residual,Frames*32);
 for Frame:=0 to Frames-1 do begin
  for Book:=0 to high(fBooks) do begin

   Code:=aCodes[(Frame*8)+Book];
   if (Code<0) or (Code>=8192) then begin
    raise EArgumentOutOfRangeException.Create('HeartCodec index outside codebook');
   end;

   for Column:=0 to 31 do begin
    Residual[(Frame*32)+Column]:=Residual[(Frame*32)+Column]+fBooks[Book][(Code*32)+Column];
   end;

  end;
 end;

 // Apply both learned projections. Reserve alternate rows for nearest-neighbor upsampling.
 SetLength(Projected,Frames*512);
 HTDemucsMultiply(Frames,512,32,@Residual[0],32,@fProjectWeight[0],32,@Projected[0],512,false,true);
 for Frame:=0 to Frames-1 do begin
  for Column:=0 to 511 do begin
   Projected[(Frame*512)+Column]:=Projected[(Frame*512)+Column]+fProjectBias[Column];
  end;
 end;

 SetLength(result,Frames*1024);
 HTDemucsMultiply(Frames,512,512,@Projected[0],512,@fConditionWeight[0],512,@result[0],1024,false,true);
 for Frame:=0 to Frames-1 do begin
  for Column:=0 to 511 do begin
   result[(Frame*1024)+Column]:=result[(Frame*1024)+Column]+fConditionBias[Column];
  end;
  Move(result[Frame*1024],result[(Frame*1024)+512],512*SizeOf(TPasLLMFloat));
 end;

end;

constructor TPasLLMHeartWaveDecoder.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint);
const Strides:array[0..4] of TPasLLMInt32=
       (
        5,
        4,
        4,
        4,
        3
       );
var Stage,Block,Width:TPasLLMInt32;
    Prefix,Name:string;

 procedure LoadConv(out aConv:TPasLLMHeartConv;const aName:string;const aInputs,aOutputs,aTaps:TPasLLMInt32;
                    const aTranspose,aWeightNorm:boolean);
 var Raw,Gain:TPasLLMFloatDynamicArray;
     Outer,Inner,Row,Column,Tap,Position,Span:TPasLLMInt32;
     Norm:TPasLLMDouble;
     Scale:TPasLLMFloat;
 begin

  aConv.Inputs:=aInputs;
  aConv.Outputs:=aOutputs;
  aConv.Taps:=aTaps;
  aConv.Bias:=HeartWeight(aCheckpoint,aName+'.bias',[aOutputs]);
  if aTranspose then begin
   Outer:=aInputs;
   Inner:=aOutputs;
  end else begin
   Outer:=aOutputs;
   Inner:=aInputs;
  end;

  // PyTorch normalizes each slice on axis zero, including for transposed kernels.
  Span:=Inner*aTaps;
  if aWeightNorm then begin
   Raw:=HeartWeight(aCheckpoint,aName+'.parametrizations.weight.original1',[Outer,Inner,aTaps]);
   Gain:=HeartWeight(aCheckpoint,aName+'.parametrizations.weight.original0',[Outer,1,1]);
   for Row:=0 to Outer-1 do begin

    Position:=Row*Span;
    Norm:=0.0;
    for Column:=0 to Span-1 do begin
     Norm:=Norm+sqr(TPasLLMDouble(Raw[Position+Column]));
    end;

    if Norm=0.0 then begin
     raise EReadError.Create('Zero HeartCodec convolution norm in '+aName);
    end;
    Scale:=Gain[Row]/sqrt(Norm);
    for Column:=0 to Span-1 do begin
     Raw[Position+Column]:=Raw[Position+Column]*Scale;
    end;

   end;
  end else begin
   Raw:=HeartWeight(aCheckpoint,aName+'.weight',[Outer,Inner,aTaps]);
  end;

  // Store ordinary convolution taps next to whole input frames for im2col.
  if aTranspose or (aTaps=1) then begin
   aConv.Weight:=Raw;
  end else begin
   SetLength(aConv.Weight,length(Raw));
   for Row:=0 to Outer-1 do begin
    for Tap:=0 to aTaps-1 do begin
     for Column:=0 to Inner-1 do begin
      aConv.Weight[(Row*Span)+(Tap*Inner)+Column]:=Raw[(Row*Span)+(Column*aTaps)+Tap];
     end;
    end;
   end;
  end;

 end;

 function Slope(const aName:string):TPasLLMFloat;
 var Values:TPasLLMFloatDynamicArray;
 begin
  Values:=HeartWeight(aCheckpoint,aName+'.weight',[1]);
  result:=Values[0];
 end;

begin

 inherited Create;

 Width:=2048;
 LoadConv(fFirst,'scalar_model.decoder.0',128,Width,5,false,true);
 for Stage:=0 to high(fStages) do begin

  Prefix:='scalar_model.decoder.'+IntToStr(Stage+1)+'.';
  LoadConv(fStages[Stage].Up,Prefix+'up_conv.layer',Width,Width div 2,Strides[Stage]*2,true,true);
  Width:=Width div 2;

  for Block:=0 to high(fStages[Stage].Blocks) do begin
   Name:=Prefix+'convs.'+IntToStr(Block)+'.';
   LoadConv(fStages[Stage].Blocks[Block].First,Name+'conv1',Width,Width,7,false,true);
   LoadConv(fStages[Stage].Blocks[Block].Second,Name+'conv2',Width,Width,1,false,true);
   fStages[Stage].Blocks[Block].FirstSlope:=Slope(Name+'activation1');
   fStages[Stage].Blocks[Block].SecondSlope:=Slope(Name+'activation2');
  end;

 end;

 LoadConv(fPost,'scalar_model.decoder.6.conv',Width,Width,7,false,false);
 fPostSlope:=Slope('scalar_model.decoder.6.activation');
 LoadConv(fOutput,'scalar_model.decoder.7',Width,1,7,false,true);

end;

function TPasLLMHeartWaveDecoder.Convolve(const aConv:TPasLLMHeartConv;const aInput:TPasLLMFloatDynamicArray;
                                          const aDilation,aPadding:TPasLLMInt32):TPasLLMFloatDynamicArray;
const TileRows=64;
var Frames,Start,Rows,Row,Source,Column,Stride,Tap,Offset:TPasLLMSizeInt;
    Patch:TPasLLMFloatDynamicArray;
    Left:PPasLLMFloat;
begin

 Frames:=length(aInput) div aConv.Inputs;
 Stride:=aConv.Taps*aConv.Inputs;
 result:=nil;
 SetLength(result,Frames*aConv.Outputs);
 if aConv.Taps>1 then begin
  SetLength(Patch,min(Frames,TileRows)*Stride);
 end;

 Start:=0;
 while Start<Frames do begin

  Rows:=min(Frames-Start,TileRows);
  if aConv.Taps=1 then begin
   Left:=@aInput[Start*aConv.Inputs];
  end else begin

   for Row:=0 to Rows-1 do begin
    for Tap:=0 to aConv.Taps-1 do begin
     Source:=Start+Row+(Tap*aDilation)-aPadding;
     Offset:=(Row*Stride)+(Tap*aConv.Inputs);
     if (Source>=0) and (Source<Frames) then begin
      Move(aInput[Source*aConv.Inputs],Patch[Offset],aConv.Inputs*SizeOf(TPasLLMFloat));
     end else begin
      FillChar(Patch[Offset],aConv.Inputs*SizeOf(TPasLLMFloat),0);
     end;
    end;
   end;
   Left:=@Patch[0];

  end;

  HTDemucsMultiply(Rows,aConv.Outputs,Stride,Left,Stride,@aConv.Weight[0],Stride,
                   @result[Start*aConv.Outputs],aConv.Outputs,false,true);
  for Row:=Start to Start+Rows-1 do begin
   Offset:=Row*aConv.Outputs;
   for Column:=0 to aConv.Outputs-1 do begin
    result[Offset+Column]:=result[Offset+Column]+aConv.Bias[Column];
   end;
  end;

  inc(Start,Rows);

 end;

end;

function TPasLLMHeartWaveDecoder.Upsample(const aConv:TPasLLMHeartConv;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Frames,Row,Column,Phase,Stride,Width,Position,Target:TPasLLMSizeInt;
    Phases:TPasLLMFloatDynamicArray;
    Value:TPasLLMFloat;
begin

 Frames:=length(aInput) div aConv.Inputs;
 Stride:=aConv.Taps div 2;
 Width:=aConv.Outputs*aConv.Taps;
 SetLength(Phases,Frames*Width);
 HTDemucsMultiply(Frames,Width,aConv.Inputs,@aInput[0],aConv.Inputs,@aConv.Weight[0],Width,
                  @Phases[0],Width,false,false);

 // The last stride of the transposed convolution is cropped by the causal decoder.
 result:=nil;
 SetLength(result,Frames*Stride*aConv.Outputs);
 for Row:=0 to Frames-1 do begin
  for Phase:=0 to Stride-1 do begin
   Target:=((Row*Stride)+Phase)*aConv.Outputs;
   for Column:=0 to aConv.Outputs-1 do begin
    Position:=(Row*Width)+(Column*aConv.Taps)+Phase;
    Value:=Phases[Position];
    if Row>0 then begin
     Value:=Value+Phases[(Position-Width)+Stride];
    end;
    result[Target+Column]:=Value+aConv.Bias[Column];
   end;
  end;
 end;

end;

procedure Activate(var aInput:TPasLLMFloatDynamicArray;const aSlope:TPasLLMFloat);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to length(aInput)-1 do begin
  if aInput[Index]<0.0 then begin
   aInput[Index]:=aInput[Index]*aSlope;
  end;
 end;
end;

function TPasLLMHeartWaveDecoder.Decode(const aLatents:TPasLLMFloatDynamicArray;const aProgress:TPasLLMHeartCodecProgress;
                                        const aWindow,aWindows:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Frames,Channel,Row,Column,Stage,Block,Dilation,Index,Width,Steps:TPasLLMSizeInt;
    Value,Branch,Repeated:TPasLLMFloatDynamicArray;
    UnitWeights:PPasLLMHeartResidual;
    Scaled:TPasLLMFloat;
begin

 result:=nil;
 if (length(aLatents) mod 256)<>0 then begin
  raise EArgumentException.Create('HeartCodec needs 128 latents per stereo channel');
 end;
 Frames:=length(aLatents) div 256;
 if Frames=0 then begin
  exit;
 end;

 // The last upsampler temporarily holds two sets of 960 by 64 channel values per input frame.
 if Frames>High(TPasLLMSizeInt) div (1920*64*SizeOf(TPasLLMFloat)) then begin
  raise ERangeError.Create('HeartCodec waveform workspace exceeds address space');
 end;
 SetLength(result,Frames*1920*2);

 // Count the five upsamplers and the output convolution for each channel.
 Steps:=2*(length(fStages)+1);
 if assigned(aProgress) then begin
  aProgress(aWindow*Steps,aWindows*Steps);
 end;

 for Channel:=0 to 1 do begin

  SetLength(Value,Frames*128);
  for Row:=0 to Frames-1 do begin
   for Column:=0 to 127 do begin
    Scaled:=aLatents[(Row*256)+(Channel*128)+Column]*9.0;
    if abs(Scaled)<8388608.0 then begin
     Scaled:=Round(Scaled);
    end;
    Value[(Row*128)+Column]:=Scaled/9.0;
   end;
  end;

  // Only the input convolution has symmetric lookahead.
  Value:=Convolve(fFirst,Value,1,2);
  for Stage:=0 to high(fStages) do begin
   Value:=Upsample(fStages[Stage].Up,Value);

   for Block:=0 to high(fStages[Stage].Blocks) do begin
    UnitWeights:=@fStages[Stage].Blocks[Block];
    Dilation:=(Block*2)+1;
    Branch:=Convolve(UnitWeights^.First,Value,Dilation,6*Dilation);
    Activate(Branch,UnitWeights^.FirstSlope);
    Branch:=Convolve(UnitWeights^.Second,Branch,1,0);
    Activate(Branch,UnitWeights^.SecondSlope);

    for Index:=0 to length(Value)-1 do begin
     Value[Index]:=Value[Index]+Branch[Index];
    end;
   end;

   if assigned(aProgress) then begin
    aProgress((aWindow*Steps)+(Channel*(length(fStages)+1))+Stage+1,aWindows*Steps);
   end;

  end;

  // Double the final time resolution before the learned postprocessor.
  Width:=fPost.Inputs;
  SetLength(Repeated,length(Value)*2);
  for Row:=0 to (length(Value) div Width)-1 do begin
   Move(Value[Row*Width],Repeated[(Row*2)*Width],Width*SizeOf(TPasLLMFloat));
   Move(Value[Row*Width],Repeated[((Row*2)+1)*Width],Width*SizeOf(TPasLLMFloat));
  end;

  Value:=Convolve(fPost,Repeated,1,6);
  Activate(Value,fPostSlope);
  Value:=Convolve(fOutput,Value,1,6);
  Move(Value[0],result[Channel*length(Value)],length(Value)*SizeOf(TPasLLMFloat));

  if assigned(aProgress) then begin
   aProgress((aWindow*Steps)+((Channel+1)*(length(fStages)+1)),aWindows*Steps);
  end;

 end;

end;

end.
