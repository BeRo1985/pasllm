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
unit PasLLM.Arch.QwenHybrid.Vision;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

function PasLLMResizeRGB(const aImage:TPasLLMLanguageImage;const aWidth,aHeight:TPasLLMInt32;
                         const aTorchvisionUInt8:boolean=false):TPasLLMUInt8DynamicArray;
function PasLLMVisionGELU(const aValue:TPasLLMFloat):TPasLLMFloat;
function PasLLMQwenImage(const aWeights:TPasLLMLanguageWeights;const aVisionConfig:TPasJSONItemObject;
                         const aImage:TPasLLMLanguageImage;const aProcessor:TPasJSONItemObject=nil):TPasLLMLanguageImageTokens;

implementation

uses SysUtils,Math,PasLLM.Backend.CPU,PasLLM.Arch.HTDemucs.Matrix;

type TPasLLMQwenDoubles=array of TPasLLMDouble;
     TPasLLMQwenFilter=record
      First:TPasLLMInt32;
      Weights:TPasLLMQwenDoubles;
     end;
     TPasLLMQwenFilters=array of TPasLLMQwenFilter;
     TPasLLMQwenChannels=array[0..2] of TPasLLMFloat;

     TPasLLMQwenGrid=record
      Columns:TPasLLMInt32;
      Rows:TPasLLMInt32;
      Patch:TPasLLMInt32;
      Temporal:TPasLLMInt32;
      Merge:TPasLLMInt32;
      Width:TPasLLMInt32;
      Heads:TPasLLMInt32;
      TableSide:TPasLLMInt32;
      Mean:TPasLLMQwenChannels;
      Std:TPasLLMQwenChannels;
      Theta:TPasLLMDouble;
     end;

// Antialiased bicubic reconstruction with the half-pixel source coordinate convention.
function Cubic(const aDistance:TPasLLMDouble):TPasLLMDouble;
var X:TPasLLMDouble;
begin

 X:=abs(aDistance);
 if X<1.0 then begin
  result:=((((1.5*X)-2.5)*X)*X)+1.0;
 end else if X<2.0 then begin
  result:=(((((-0.5*X)+2.5)*X)-4.0)*X)+2.0;
 end else begin
  result:=0.0;
 end;

end;

function Filters(const aSource,aTarget:TPasLLMInt32;const aTorchvisionUInt8:boolean):TPasLLMQwenFilters;
var Index,Tap,First,Last,Factor:TPasLLMInt32;
    Scale,Radius,Center,Sum,Maximum,Value:TPasLLMDouble;
    Filter:^TPasLLMQwenFilter;
begin

 result:=nil;
 SetLength(result,aTarget);
 if aTorchvisionUInt8 then begin
  Scale:=TPasLLMDouble(aSource)/aTarget;
 end else begin
  Scale:=aSource/aTarget;
 end;
 Radius:=max(1.0,Scale);
 Maximum:=0.0;
 for Index:=0 to aTarget-1 do begin

  Center:=(Index+0.5)*Scale;
  First:=max(0,floor((Center-(2.0*Radius))+0.5));
  Last:=min(aSource,floor((Center+(2.0*Radius))+0.5));
  Filter:=@result[Index];
  Filter^.First:=First;
  SetLength(Filter^.Weights,Last-First);

  Sum:=0.0;
  for Tap:=First to Last-1 do begin
   Filter^.Weights[Tap-First]:=Cubic(((Tap+0.5)-Center)/Radius);
   Sum:=Sum+Filter^.Weights[Tap-First];
  end;
  for Tap:=0 to length(Filter^.Weights)-1 do begin
   Filter^.Weights[Tap]:=Filter^.Weights[Tap]/Sum;
   Maximum:=max(Maximum,Filter^.Weights[Tap]);
  end;

 end;

 if aTorchvisionUInt8 then begin

  // Torchvision chooses one signed 16-bit coefficient precision for the entire axis.
  Factor:=1;
  while (Factor<(1 shl 22)) and ((Maximum*(Factor*2))<32767.5) do begin
   Factor:=Factor*2;
  end;

  // Binary fractions keep the existing byte resampler's dot products exact.
  for Index:=0 to high(result) do begin
   Filter:=@result[Index];
   for Tap:=0 to high(Filter^.Weights) do begin
    Value:=Filter^.Weights[Tap]*Factor;
    if Value<0.0 then begin
     Value:=trunc(Value-0.5);
    end else begin
     Value:=trunc(Value+0.5);
    end;
    Filter^.Weights[Tap]:=Value/Factor;
   end;
  end;

 end;

end;

function CheckedCount(const aRows,aColumns:TPasLLMInt64):TPasLLMSizeInt;
begin
 if ((aRows<=0) or (aColumns<=0)) or (aRows>(High(TPasLLMSizeInt) div (aColumns*SizeOf(TPasLLMFloat)))) then begin
  raise ERangeError.Create('Qwen image dimensions exceed the addressable tensor size');
 end;
 result:=aRows*aColumns;
end;

function PasLLMResizeRGB(const aImage:TPasLLMLanguageImage;const aWidth,aHeight:TPasLLMInt32;
                         const aTorchvisionUInt8:boolean):TPasLLMUInt8DynamicArray;
var Horizontal:TPasLLMUInt8DynamicArray;
    XFilter,YFilter:TPasLLMQwenFilters;
    Row,Column,Channel,Tap,Base:TPasLLMInt32;
    Sum:TPasLLMDouble;
begin

 result:=nil;
 if (aWidth=aImage.Width) and (aHeight=aImage.Height) then begin
  result:=aImage.RGB;
  exit;
 end;

 XFilter:=Filters(aImage.Width,aWidth,aTorchvisionUInt8);
 YFilter:=Filters(aImage.Height,aHeight,aTorchvisionUInt8);
 SetLength(Horizontal,CheckedCount(aImage.Height,TPasLLMInt64(aWidth)*3));
 for Row:=0 to aImage.Height-1 do begin
  for Column:=0 to aWidth-1 do begin
   for Channel:=0 to 2 do begin

    Sum:=0.0;
    Base:=(((Row*aImage.Width)+XFilter[Column].First)*3)+Channel;
    for Tap:=0 to length(XFilter[Column].Weights)-1 do begin
     Sum:=Sum+(XFilter[Column].Weights[Tap]*aImage.RGB[Base+(Tap*3)]);
    end;
    Horizontal[(((Row*aWidth)+Column)*3)+Channel]:=min(255,max(0,floor(Sum+0.5)));

   end;
  end;
 end;

 SetLength(result,CheckedCount(aHeight,TPasLLMInt64(aWidth)*3));
 for Row:=0 to aHeight-1 do begin
  for Column:=0 to aWidth-1 do begin
   for Channel:=0 to 2 do begin

    Sum:=0.0;
    Base:=(((YFilter[Row].First*aWidth)+Column)*3)+Channel;
    for Tap:=0 to length(YFilter[Row].Weights)-1 do begin
     Sum:=Sum+(YFilter[Row].Weights[Tap]*Horizontal[Base+((Tap*aWidth)*3)]);
    end;
    result[(((Row*aWidth)+Column)*3)+Channel]:=min(255,max(0,floor(Sum+0.5)));

   end;
  end;
 end;

end;

procedure ReadChannels(const aProcessor:TPasJSONItemObject;const aName:string;var aChannels:TPasLLMQwenChannels);
var Values:TPasJSONItemArray;
    Channel:TPasLLMInt32;
begin

 Values:=nil;
 if assigned(aProcessor) then begin
  Values:=aProcessor.Properties[aName] as TPasJSONItemArray;
 end;
 for Channel:=0 to 2 do begin
  aChannels[Channel]:=0.5;
 end;

 if assigned(Values) then begin
  if Values.Count<>3 then begin
   raise ERangeError.Create('Qwen processor needs three '+aName+' channels');
  end;
  for Channel:=0 to 2 do begin
   aChannels[Channel]:=TPasJSON.GetNumber(Values.Items[Channel]);
  end;
 end;

end;

function ImageGrid(const aVision,aProcessor:TPasJSONItemObject;const aImage:TPasLLMLanguageImage):TPasLLMQwenGrid;
var Source:TPasJSONItemObject;
    Size,Rope:TPasJSONItemObject;
    Factor,Width,Height,Table:TPasLLMInt32;
    MinPixels,MaxPixels:TPasLLMInt64;
    Ratio:TPasLLMDouble;
begin

 result:=Default(TPasLLMQwenGrid);
 if (not assigned(aVision)) or ((aImage.Width<=0) or (aImage.Height<=0)) then begin
  raise EArgumentException.Create('Qwen expects a vision configuration and a nonempty RGB image');
 end;
 if (TPasLLMInt64(aImage.Width)*aImage.Height)<>(length(aImage.RGB) div 3) then begin
  raise EArgumentException.Create('Incorrect Qwen RGB8 image dimensions');
 end;
 if ((length(aImage.RGB) mod 3)<>0) or ((max(aImage.Width,aImage.Height)/min(aImage.Width,aImage.Height))>200.0) then begin
  raise EArgumentException.Create('Invalid Qwen RGB8 image shape or aspect ratio');
 end;

 result.Patch:=TPasJSON.GetInt64(aVision.Properties['patch_size'],16);
 result.Merge:=TPasJSON.GetInt64(aVision.Properties['spatial_merge_size'],2);
 result.Temporal:=TPasJSON.GetInt64(aVision.Properties['temporal_patch_size'],2);
 result.Width:=TPasJSON.GetInt64(aVision.Properties['hidden_size']);
 result.Heads:=TPasJSON.GetInt64(aVision.Properties['num_heads']);
 Table:=TPasJSON.GetInt64(aVision.Properties['num_position_embeddings']);
 if ((min(min(result.Patch,result.Merge),min(result.Temporal,result.Heads))<1) or (Table<1)) or
    ((result.Width<1) or ((result.Width mod (4*result.Heads))<>0)) then begin
  raise ERangeError.Create('Invalid Qwen image encoder dimensions');
 end;
 result.TableSide:=round(sqrt(Table));
 if sqr(result.TableSide)<>Table then begin
  raise ERangeError.Create('Qwen vision position table must be square');
 end;

 Source:=aProcessor;
 if assigned(Source) and (Source.Properties['image_processor'] is TPasJSONItemObject) then begin
  Source:=Source.Properties['image_processor'] as TPasJSONItemObject;
 end;

 MinPixels:=65536;
 MaxPixels:=16777216;
 if assigned(Source) then begin
  Size:=Source.Properties['size'] as TPasJSONItemObject;
  if assigned(Size) then begin
   MinPixels:=TPasJSON.GetInt64(Size.Properties['shortest_edge'],MinPixels);
   MaxPixels:=TPasJSON.GetInt64(Size.Properties['longest_edge'],MaxPixels);
  end;
  MinPixels:=TPasJSON.GetInt64(Source.Properties['min_pixels'],MinPixels);
  MaxPixels:=TPasJSON.GetInt64(Source.Properties['max_pixels'],MaxPixels);
 end;

 if (MinPixels<=0) or (MaxPixels<MinPixels) then begin
  raise ERangeError.Create('Invalid Qwen vision processor pixel limits');
 end;
 ReadChannels(Source,'image_mean',result.Mean);
 ReadChannels(Source,'image_std',result.Std);
 if min(result.Std[0],min(result.Std[1],result.Std[2]))<=0.0 then begin
  raise ERangeError.Create('Invalid Qwen vision processor normalization');
 end;

 result.Theta:=10000.0;
 Rope:=aVision.Properties['rope_parameters'] as TPasJSONItemObject;
 if assigned(Rope) then begin
  result.Theta:=TPasJSON.GetNumber(Rope.Properties['rope_theta'],result.Theta);
 end;
 if result.Theta<=0 then begin
  raise ERangeError.Create('Invalid Qwen vision rotary frequency');
 end;

 // Round to a complete merged cell, then clamp the pixel budget at the original aspect ratio.
 Factor:=result.Patch*result.Merge;
 Width:=round(aImage.Width/Factor)*Factor;
 Height:=round(aImage.Height/Factor)*Factor;
 if (TPasLLMInt64(Width)*Height)>MaxPixels then begin
  Ratio:=sqrt((TPasLLMDouble(aImage.Width)*aImage.Height)/MaxPixels);
  Width:=max(Factor,floor((aImage.Width/Ratio)/Factor)*Factor);
  Height:=max(Factor,floor((aImage.Height/Ratio)/Factor)*Factor);
 end else if (TPasLLMInt64(Width)*Height)<MinPixels then begin
  Ratio:=sqrt(MinPixels/(TPasLLMDouble(aImage.Width)*aImage.Height));
  Width:=ceil((aImage.Width*Ratio)/Factor)*Factor;
  Height:=ceil((aImage.Height*Ratio)/Factor)*Factor;
 end;
 result.Columns:=Width div result.Patch;
 result.Rows:=Height div result.Patch;

end;

procedure Location(const aGrid:TPasLLMQwenGrid;const aRow:TPasLLMInt32;out aX,aY:TPasLLMInt32);
var Cell,Local,Columns:TPasLLMInt32;
begin

 Columns:=aGrid.Columns div aGrid.Merge;
 Cell:=aRow div sqr(aGrid.Merge);
 Local:=aRow mod sqr(aGrid.Merge);
 aX:=((Cell mod Columns)*aGrid.Merge)+(Local mod aGrid.Merge);
 aY:=((Cell div Columns)*aGrid.Merge)+(Local div aGrid.Merge);

end;

function Affine(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                const aIn,aOut:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Bias:TPasLLMFloatDynamicArray;
    Index:TPasLLMSizeInt;
begin

 result:=aWeights.LinearRows(aPrefix+'.weight',aInput,aIn);
 Bias:=aWeights.Read(aPrefix+'.bias');
 if (length(Bias)<>aOut) or (length(result)<>CheckedCount(length(aInput) div aIn,aOut)) then begin
  raise ERangeError.Create('Invalid Qwen image affine dimensions '+aPrefix);
 end;
 for Index:=0 to length(result)-1 do begin
  result[Index]:=result[Index]+Bias[Index mod aOut];
 end;

end;

function Patches(const aWeights:TPasLLMLanguageWeights;const aGrid:TPasLLMQwenGrid;
                 const aImage:TPasLLMLanguageImage):TPasLLMFloatDynamicArray;
const ChunkSize=64;
var RGB:TPasLLMUInt8DynamicArray;
    Batch,Embeddings,Table:TPasLLMFloatDynamicArray;
    Count,First,Rows,Index,PixelWidth,RowWidth,Channel,Frame,Y,X,LocalX,LocalY,Offset,Input:TPasLLMInt32;
    H,W,DY,DX:TPasLLMFloat;
    Left,Top,Right,Bottom:TPasLLMInt32;
    A,B,C,D:TPasLLMFloat;
begin

 result:=nil;
 Count:=aGrid.Columns*aGrid.Rows;
 RowWidth:=((3*aGrid.Temporal)*aGrid.Patch)*aGrid.Patch;
 PixelWidth:=aGrid.Columns*aGrid.Patch;
 RGB:=PasLLMResizeRGB(aImage,PixelWidth,aGrid.Rows*aGrid.Patch);
 SetLength(result,CheckedCount(Count,aGrid.Width));

 // A still image repeats the RGB frame across the temporal extent of its Conv3D filter.
 First:=0;
 while First<Count do begin
  Rows:=min(ChunkSize,Count-First);
  SetLength(Batch,CheckedCount(Rows,RowWidth));
  Input:=0;
  for Index:=0 to Rows-1 do begin
   Location(aGrid,First+Index,X,Y);
   for Channel:=0 to 2 do begin
    for Frame:=0 to aGrid.Temporal-1 do begin
     for LocalY:=0 to aGrid.Patch-1 do begin
      Offset:=(((((Y*aGrid.Patch)+LocalY)*PixelWidth)+(X*aGrid.Patch))*3)+Channel;
      for LocalX:=0 to aGrid.Patch-1 do begin
       Batch[Input]:=((RGB[Offset+(LocalX*3)]/255.0)-aGrid.Mean[Channel])/aGrid.Std[Channel];
       inc(Input);
      end;
     end;
    end;
   end;
  end;

  Embeddings:=Affine(aWeights,'model.visual.patch_embed.proj',Batch,RowWidth,aGrid.Width);
  Move(Embeddings[0],result[First*aGrid.Width],length(Embeddings)*SizeOf(TPasLLMFloat));
  inc(First,Rows);
 end;

 // Bilinear learned positions use aligned corners before the rotary transformer layers.
 Table:=aWeights.Read('model.visual.pos_embed.weight');
 if length(Table)<>CheckedCount(sqr(aGrid.TableSide),aGrid.Width) then begin
  raise ERangeError.Create('Invalid Qwen image position table');
 end;
 for Index:=0 to Count-1 do begin
  Location(aGrid,Index,X,Y);
  H:=(Y*(aGrid.TableSide-1))/max(1,aGrid.Rows-1);
  W:=(X*(aGrid.TableSide-1))/max(1,aGrid.Columns-1);
  Left:=floor(W);
  Top:=floor(H);
  Right:=min(aGrid.TableSide-1,Left+1);
  Bottom:=min(aGrid.TableSide-1,Top+1);
  DX:=W-Left;
  DY:=H-Top;
  A:=(1.0-DY)*(1.0-DX);
  B:=(1.0-DY)*DX;
  C:=DY*(1.0-DX);
  D:=DY*DX;

  Offset:=Index*aGrid.Width;
  for Channel:=0 to aGrid.Width-1 do begin
   result[Offset+Channel]:=result[Offset+Channel]+
                           ((A*Table[(((Top*aGrid.TableSide)+Left)*aGrid.Width)+Channel])+
                            (B*Table[(((Top*aGrid.TableSide)+Right)*aGrid.Width)+Channel]))+
                           ((C*Table[(((Bottom*aGrid.TableSide)+Left)*aGrid.Width)+Channel])+
                            (D*Table[(((Bottom*aGrid.TableSide)+Right)*aGrid.Width)+Channel]));
  end;
 end;

end;

function Normalize(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                   const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Scale,Bias:TPasLLMFloatDynamicArray;
    Base:TPasLLMSizeInt;
    Channel:TPasLLMInt32;
    Mean,Variance,Inverse:TPasLLMDouble;
begin

 result:=nil;
 Scale:=aWeights.Read(aPrefix+'.weight');
 Bias:=aWeights.Read(aPrefix+'.bias');
 if ((length(Scale)<>aWidth) or (length(Bias)<>aWidth)) or ((length(aInput) mod aWidth)<>0) then begin
  raise ERangeError.Create('Invalid Qwen image LayerNorm dimensions '+aPrefix);
 end;

 SetLength(result,length(aInput));
 Base:=0;
 while Base<length(aInput) do begin

  Mean:=0.0;
  for Channel:=0 to aWidth-1 do begin
   Mean:=Mean+aInput[Base+Channel];
  end;
  Mean:=Mean/aWidth;

  Variance:=0.0;
  for Channel:=0 to aWidth-1 do begin
   Variance:=Variance+sqr(aInput[Base+Channel]-Mean);
  end;
  Inverse:=1.0/sqrt((Variance/aWidth)+1.0e-6);
  for Channel:=0 to aWidth-1 do begin
   result[Base+Channel]:=(((aInput[Base+Channel]-Mean)*Inverse)*Scale[Channel])+Bias[Channel];
  end;
  inc(Base,aWidth);

 end;

end;

function ImageRotary(const aGrid:TPasLLMQwenGrid):TPasLLMFloatDynamicArray;
var Row,Pair,HeadWidth,Quarter,X,Y,Position:TPasLLMInt32;
    Frequency:TPasLLMFloatDynamicArray;
    Angle:TPasLLMFloat;
begin

 result:=nil;
 HeadWidth:=aGrid.Width div aGrid.Heads;
 Quarter:=HeadWidth div 4;
 SetLength(Frequency,Quarter);
 for Pair:=0 to Quarter-1 do begin
  Frequency[Pair]:=power(aGrid.Theta,-Pair/Quarter);
 end;

 SetLength(result,CheckedCount(TPasLLMInt64(aGrid.Rows)*aGrid.Columns,HeadWidth));
 for Row:=0 to (aGrid.Rows*aGrid.Columns)-1 do begin
  Location(aGrid,Row,X,Y);
  for Pair:=0 to (HeadWidth div 2)-1 do begin
   if Pair<Quarter then begin
    Position:=Y;
   end else begin
    Position:=X;
   end;
   Angle:=Position*Frequency[Pair mod Quarter];
   result[(Row*HeadWidth)+(Pair*2)]:=sin(Angle);
   result[((Row*HeadWidth)+(Pair*2))+1]:=cos(Angle);
  end;
 end;

end;

function Attend(const aGrid:TPasLLMQwenGrid;const aQKV,aTable:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
const TileRows=32;
var Query,Key,Value,Scores:TPasLLMFloatDynamicArray;
    Rows,HeadWidth,Row,Head,Offset,Source,First,Left,Right,Count,Column,Pair:TPasLLMInt32;
    Scale,Maximum,Sum:TPasLLMFloat;

 procedure Rotate(var aValues:TPasLLMFloatDynamicArray;const aLeft,aRight:TPasLLMInt32;const aSine,aCosine:TPasLLMFloat);
 var X,Y:TPasLLMFloat;
 begin
  X:=aValues[aLeft];
  Y:=aValues[aRight];
  aValues[aLeft]:=(X*aCosine)-(Y*aSine);
  aValues[aRight]:=(Y*aCosine)+(X*aSine);
 end;

begin

 result:=nil;
 Rows:=aGrid.Rows*aGrid.Columns;
 HeadWidth:=aGrid.Width div aGrid.Heads;
 Scale:=1.0/sqrt(HeadWidth);
 SetLength(result,CheckedCount(Rows,aGrid.Width));
 SetLength(Query,length(result));
 SetLength(Key,length(result));
 SetLength(Value,length(result));
 for Row:=0 to Rows-1 do begin

  Offset:=Row*aGrid.Width;
  Source:=Offset*3;
  Move(aQKV[Source],Query[Offset],aGrid.Width*SizeOf(TPasLLMFloat));
  Move(aQKV[Source+aGrid.Width],Key[Offset],aGrid.Width*SizeOf(TPasLLMFloat));
  Move(aQKV[Source+(2*aGrid.Width)],Value[Offset],aGrid.Width*SizeOf(TPasLLMFloat));

  for Head:=0 to aGrid.Heads-1 do begin
   for Pair:=0 to (HeadWidth div 2)-1 do begin
    Left:=(Offset+(Head*HeadWidth))+Pair;
    Right:=Left+(HeadWidth div 2);
    Source:=(Row*HeadWidth)+(Pair*2);
    Rotate(Query,Left,Right,aTable[Source],aTable[Source+1]);
    Rotate(Key,Left,Right,aTable[Source],aTable[Source+1]);
   end;
  end;

 end;

 // Evaluate bidirectional attention in query tiles so the score buffer grows linearly with the image.
 SetLength(Scores,CheckedCount(min(TileRows,Rows),Rows));
 for Head:=0 to aGrid.Heads-1 do begin
  First:=0;
  while First<Rows do begin

   Count:=min(TileRows,Rows-First);
   Offset:=(First*aGrid.Width)+(Head*HeadWidth);
   HTDemucsMultiply(Count,Rows,HeadWidth,@Query[Offset],aGrid.Width,@Key[Head*HeadWidth],aGrid.Width,
                    @Scores[0],Rows,false,true);

   for Row:=0 to Count-1 do begin
    Source:=Row*Rows;
    Maximum:=-MaxSingle;
    for Column:=0 to Rows-1 do begin
     Maximum:=max(Maximum,Scores[Source+Column]);
    end;
    Sum:=0.0;
    for Column:=0 to Rows-1 do begin
     Scores[Source+Column]:=exp((Scores[Source+Column]-Maximum)*Scale);
     Sum:=Sum+Scores[Source+Column];
    end;
    for Column:=0 to Rows-1 do begin
     Scores[Source+Column]:=Scores[Source+Column]/Sum;
    end;
   end;

   HTDemucsMultiply(Count,HeadWidth,Rows,@Scores[0],Rows,@Value[Head*HeadWidth],aGrid.Width,
                    @result[Offset],aGrid.Width,false,false);
   inc(First,Count);

  end;
 end;

end;

// The merger uses the Gaussian CDF, while the ViT blocks use the tanh GELU approximation.
function PasLLMVisionGELU(const aValue:TPasLLMFloat):TPasLLMFloat;
var T,Polynomial,Tail:TPasLLMDouble;
begin

 T:=1.0/(1.0+(0.2316419*abs(aValue)));
 Polynomial:=(1.330274429*T)-1.821255978;
 Polynomial:=(Polynomial*T)+1.781477937;
 Polynomial:=(Polynomial*T)-0.356563782;
 Polynomial:=((Polynomial*T)+0.31938153)*T;
 Tail:=(0.3989422804014327*exp(-0.5*sqr(TPasLLMDouble(aValue))))*Polynomial;
 if aValue<0.0 then begin
  result:=aValue*Tail;
 end else begin
  result:=aValue*(1.0-Tail);
 end;

end;

procedure Add(var aInput:TPasLLMFloatDynamicArray;const aResidual:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
    Entry:PPasLLMFloat;
begin
 for Index:=0 to length(aInput)-1 do begin
  Entry:=@aInput[Index];
  Entry^:=Entry^+aResidual[Index];
 end;
end;

function PasLLMQwenImage(const aWeights:TPasLLMLanguageWeights;const aVisionConfig:TPasJSONItemObject;
                         const aImage:TPasLLMLanguageImage;const aProcessor:TPasJSONItemObject):TPasLLMLanguageImageTokens;
var Grid:TPasLLMQwenGrid;
    Hidden,Branch,Attention,Rotary:TPasLLMFloatDynamicArray;
    Layer,Index,Layers,Intermediate,Merged,Output:TPasLLMInt32;
    Prefix:string;
begin

 result:=Default(TPasLLMLanguageImageTokens);
 Grid:=ImageGrid(aVisionConfig,aProcessor,aImage);
 Intermediate:=TPasJSON.GetInt64(aVisionConfig.Properties['intermediate_size']);
 Layers:=TPasJSON.GetInt64(aVisionConfig.Properties['depth']);
 Output:=TPasJSON.GetInt64(aVisionConfig.Properties['out_hidden_size']);
 if ((Output<=0) or (Intermediate<=0)) or (Layers<=0) then begin
  raise ERangeError.Create('Invalid Qwen vision transformer or merger configuration');
 end;

 Hidden:=Patches(aWeights,Grid,aImage);
 Rotary:=ImageRotary(Grid);
 for Layer:=0 to Layers-1 do begin

  Prefix:=('model.visual.blocks.'+IntToStr(Layer))+'.';
  Branch:=Normalize(aWeights,Prefix+'norm1',Hidden,Grid.Width);
  Branch:=Affine(aWeights,Prefix+'attn.qkv',Branch,Grid.Width,3*Grid.Width);
  Attention:=Attend(Grid,Branch,Rotary);
  Add(Hidden,Affine(aWeights,Prefix+'attn.proj',Attention,Grid.Width,Grid.Width));

  Branch:=Normalize(aWeights,Prefix+'norm2',Hidden,Grid.Width);
  Branch:=Affine(aWeights,Prefix+'mlp.linear_fc1',Branch,Grid.Width,Intermediate);
  for Index:=0 to length(Branch)-1 do begin
   Branch[Index]:=GELU(Branch[Index]);
  end;
  Add(Hidden,Affine(aWeights,Prefix+'mlp.linear_fc2',Branch,Intermediate,Grid.Width));

 end;

 // Adjacent rows of the ViT are already ordered by cell and by position within the cell.
 Merged:=sqr(Grid.Merge)*Grid.Width;
 Prefix:='model.visual.merger.';
 Branch:=Normalize(aWeights,Prefix+'norm',Hidden,Grid.Width);
 Branch:=Affine(aWeights,Prefix+'linear_fc1',Branch,Merged,Merged);
 for Index:=0 to length(Branch)-1 do begin
  Branch[Index]:=PasLLMVisionGELU(Branch[Index]);
 end;
 result.Values:=Affine(aWeights,Prefix+'linear_fc2',Branch,Merged,Output);
 result.Width:=Grid.Columns div Grid.Merge;
 result.Height:=Grid.Rows div Grid.Merge;

end;

end.
